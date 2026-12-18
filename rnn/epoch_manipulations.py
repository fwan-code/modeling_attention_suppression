"""Epoch-by-epoch attention and suppression analysis.
Derived from Unified_RNN_Attention_Suppression_Full_by_Epoch.ipynb.
No retraining or modification of checkpoint weights.
Run from repository root: python -m rnn.epoch_manipulations
"""

import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pdb
import torch
from torch.utils.data import Dataset,DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torch.nn as nn
import torch.optim as optim
import sys
from scipy import signal,special
from scipy.stats import gamma
import math
import random
import pandas as pd

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class gaussian_bump(object):
    """
    Dataset of 1-D guassian moving bump
    input:
       N             : input size
       Ntask         : number of tasks
       Ndirec        : number of directions (right and left)
       visualRange   : visual input range e.g.(-50~50 degree)
       sacon         : time of saccade onset (ms)
       input_pattern : flag of training paradigm, 0 means memory only, 1 means visually guided only, 2 means combined.
       sigma         : sigma of the gaussian bump
       gammaInput    : flag of the input as gamma function or step function
       step_cd       : flag of the type of cd signal,True is step function, False is smooth function
    output:
       see the more details in function build_dataset()

    """
    def __init__(self,N,Ntask,Ndirec,visualRange,startpos,sacon,input_pattern=0,sigma=10.,gammaInput=True,step_cd = True,cdSigma=60, sacDur=50,sacAmp=25.0):
        """
        Initialize function.

        """

        self.N = N
        self.Ntask = Ntask
        self.Ndirec = Ndirec
        self.visualRange = visualRange
        self.delta_theta = visualRange/N # degrees per pixel
        self.sigma = sigma
        self.startpos = startpos
        self.input_pattern = input_pattern
        self.sacon = sacon
        self.gammaInput = gammaInput # True is use gamma function, False is step function
        self.gammaShape = 5
        self.gammaScale = 10
        self.sacDur = int(sacDur)
        self.sacamp = float(sacAmp)
        self.sacend = self.sacon + self.sacDur # compute the end time of saccade
        self.eyetrace = self._eyetrace()

        self.cdSigma = cdSigma
        self.Jcdm = 0.97

        self.stiDelay = 50 # 35 ms visual delay (ms)
        self.outpad = 85 #200   # duration of the static bump after saccade end  (ms)
        self.spDur = 200 # saccade supression duration (ms)
        #self.sacDelay = 50 # (ms) not used
        self.tot_len = self.sacend+self.stiDelay+self.outpad
        if step_cd:
           self._getcd = self._get_step_cd # step cd signal

        else:
           self._getcd = self._get_smooth_cd # smooth cd signal

    def _gaussian(self,x):
        """
        1-D guassian bump without periodical boundary
        Input   x : position of  center of gaussian bump (pixel)
        Output  g : 1-D guassian bump (N,)

        """


        theta = np.arange(0, self.visualRange,self.delta_theta)
        g = np.exp(-(theta-x*self.delta_theta)**2/2./self.sigma**2)

        return  g
    def _gaussian_circ(self,x):
        """
        Not used
        1-D guassian bump with Periodical boundary
        Input   x : position of  center of gaussian bump (pixel)
        Output  g : 1-D guassian bump  (N,)

        """

        delta_theta =  self.visualRange/self.N
        theta = np.arange(0, self.visualRange,delta_theta)
        delta_theta =  self.visualRange/self.N
        theta = np.arange(0, self.visualRange,delta_theta)
        mu_shifted = np.mod(x*self.delta_theta-theta[0],visualRange) + theta[0]

        nd = abs(theta-mu_shifted)
        nd = np.minimum(nd,visualRange-nd)

        g = np.exp(-0.5*nd**2/self.sigma**2)

        return g #shape  (320,)
    def _eyetrace(self):
        """
        Create the eye trace by
        Using sigmoid function to simulate eye trace during saccade

        """

        oversample = 5
        total_pts = oversample * 2 * self.sacDur

        xbins = np.linspace(-10, 10, total_pts)
        z = 1 / (1 + np.exp(-0.53 * xbins))

        center = total_pts // 2
        start = center - (oversample * self.sacDur) // 2
        end = start + oversample * self.sacDur

        fine = z[start:end]

        idx = np.linspace(0, len(fine)-1, self.sacDur)
        eyetrace = np.interp(idx, np.arange(len(fine)), fine)

        eyetrace = eyetrace - eyetrace[0]
        eyetrace = eyetrace / eyetrace[-1]
        eyetrace = eyetrace * self.sacamp

        return eyetrace

    def _cd_cdf_shift(self):
        """
        Use actual generated CD signal to compute cumulative shift.
        Returns (t0, t1, shift)
        """

        # Get CD signal
        cd = self._getcd()  # shape: (task, direction, N, time, 2)

        # Use right-moving direction as template (they are symmetric anyway)
        # Take first task, right direction, first spatial unit, CD bit 0
        cd_time = cd[0, 0, 0, :, 0].numpy()  # shape: (tot_len,)

        # Find nonzero CD window
        active = np.where(cd_time > 0)[0]
        if len(active) == 0:
            return 0, 0, np.array([])

        # Define the start and end of the cd signal
        t0 = active[0]
        t1 = active[-1] + 1

        # Extract CD window
        z = cd_time[t0:t1]

        # Compute cumulative sum
        cdf = np.cumsum(z)

        # Normalize to [0, 1]
        if cdf[-1] > 0:
            cdf = cdf / cdf[-1]

        # Scale to saccade amplitude
        shift = cdf * self.sacamp

        return t0, t1, shift

    def _get_static_bumps(self,dur,s=0):
       """
       create static gaussian bumps for padding, dur is the duration of the bumps (ms)
       """

       g = self._gaussian(s)
       #pdb.set_trace()
       g = np.broadcast_to(g,(dur,g.shape[0]))
       return g

    def _gammaInput(self):
      """
      Gamma function
      """
      t = np.linspace(0,self.tot_len,self.tot_len)
      amp = gamma.pdf(t,self.gammaShape,0,self.gammaScale) # shape=5,loc=0ms(start at 0ms),scale=10ms
      amp = amp/np.max(amp)

      return amp

    def _get_step_cd(self):
      """

      Create the step version of time course of 2-bits cd signal for right and left moving bump
      sacDur = len(self.eyetrace)

      """
      # Intialize the cd matrix (NumOfTasks,NumOfDirections,N,Time,3)
      cd = torch.zeros(self.Ntask, self.Ndirec, len(self.startpos), self.tot_len, 2)

      # set correct cd during saccade
      for t in range(self.sacon,self.sacend):
          cd[:,0,:,t,0] = 1 # 1st bit for right moving
          cd[:,1,:,t,1] = 1 # 2nd bit for left moving

      #cd[:,:,:,:self.stiDelay,:] = 0 # Don't output anything at the beginning 50ms
      return cd

    def _get_smooth_cd(self):
        sigma = self.cdSigma
        peak  = self.Jcdm
        half_width = int(4 * sigma)

        n_pos = len(self.startpos)
        cd = torch.zeros(self.Ntask, self.Ndirec, n_pos, self.tot_len, 2)

        cd_peak_time = (self.sacon + self.sacend) // 2

        t = torch.linspace(-half_width, half_width, 2 * half_width)
        gaussian = peak * torch.exp(-(t**2) / (2 * sigma**2))

        start_time = cd_peak_time - half_width
        end_time   = cd_peak_time + half_width

        write_start = max(start_time, 0)
        write_end = min(end_time, self.tot_len)

        g_start = write_start - start_time
        g_end = g_start + (write_end - write_start)

        cd[:, 0, :, write_start:write_end, 0] = gaussian[g_start:g_end]
        cd[:, 1, :, write_start:write_end, 1] = gaussian[g_start:g_end]

        return cd

    # def _get_smooth_cd(self):
    #     """

    #     Create the smooth version of time course of 2-bits cd signal for right and left moving bump
    #     sacDur = len(self.eyetrace)

    #     """

    #     sigma = self.cdSigma
    #     peak  = self.Jcdm
    #     half_width = int(4 * sigma)

    #     n_pos = len(self.startpos)
    #     cd = torch.zeros(self.Ntask, self.Ndirec, n_pos, self.tot_len, 2)

    #     cd_peak_time = (self.sacon + self.sacend) // 2

    #     # Local Gaussian
    #     t = torch.linspace(-half_width, half_width, 2 * half_width)
    #     gaussian = peak * torch.exp(-(t**2) / (2 * sigma**2))

    #     start_time = cd_peak_time - half_width
    #     end_time   = cd_peak_time + half_width

    #     # Direct write (no checks)
    #     cd[:, 0, :, start_time:end_time, 0] = gaussian
    #     cd[:, 1, :, start_time:end_time, 1] = gaussian

    #     return cd


    def _get_bumps(self,s=0):
        # """
        # Create the input gaussian bump start from s (pixel)
        # when t ~ [0,self.sacon+self.stiDelay] the gaussian bump is static
        # when t ~ [self.sacon+self.stiDelay,end] the gaussian bump is moving, the instaneous postion is from self.eyetrace
        # """

        tot_len = self.tot_len
        end_pos = s + self.sacamp

        # -------------------------
        # Input
        # -------------------------
        tmp_tot_len = self.sacend + self.stiDelay
        right_input = np.zeros((tot_len, self.N))

        # before output padding: static, then moving
        right_input[:self.sacon + self.stiDelay] = self._get_static_bumps(
            self.sacon + self.stiDelay, s
        )

        for t in range(self.sacon + self.stiDelay, tmp_tot_len):
            right_input[t, :] = self._gaussian(
                self.eyetrace[t - self.sacon - self.stiDelay] + s
            )

        # end padding
        right_input[-self.outpad:] = self._get_static_bumps(self.outpad, end_pos)

        right_input = 0.5 * right_input

        # left input by flip
        left_input = np.flip(right_input, 1)

        # -------------------------
        # Output
        # -------------------------
        right_output = np.zeros((tot_len, self.N))
        cd_start_time, cd_end_time, cumulative_shift = self._cd_cdf_shift()

        # 1) before CD: static at start position
        right_output[:cd_start_time, :] = self._get_static_bumps(cd_start_time, s)

        # 2) during CD: remapping
        for step_index, current_displacement in enumerate(cumulative_shift):
            current_time = cd_start_time + step_index
            right_output[current_time, :] = self._gaussian(s + current_displacement)

        # 3) after CD: static at end position
        right_output[cd_end_time:, :] = self._get_static_bumps(
            tot_len - cd_end_time, end_pos
        )

        # left output by flip
        left_output = np.flip(right_output, 1)

        return right_input, left_input, right_output, left_output

    def _getAttenPos(self):
      """
      Create position of attentional modulation which is the input in the retinotopic location

      """
      attpos = np.zeros(self.tot_len)
      attpos[:self.sacon] = self.sacamp
      attpos[self.sacon:self.sacend] = self.sacamp-self.eyetrace
      return attpos

    def _dataset(self):
        """
        Helper function for generating dataset

        stim1_input, right moving input gaussian bumps (NumOfSamples,time,InputSize)
        stim2_input, left moving input gaussian bumps (NumOfSamples,time,InputSize)

        stim1_output, right moving output gaussian bumps (NumOfSamples,time,InputSize)
        stim2_output, left moving output gaussian bumps (NumOfSamples,time,InputSize)

        """

        tot_len = self.tot_len
        n_pos = len(self.startpos)

        stim1_input = np.zeros((n_pos, tot_len, self.N))
        stim2_input = np.zeros((n_pos, tot_len, self.N))

        stim1_output = np.zeros((n_pos, tot_len, self.N))
        stim2_output = np.zeros((n_pos, tot_len, self.N))

        for i, s in enumerate(self.startpos):
            stim1_input[i], stim2_input[i], stim1_output[i], stim2_output[i] = self._get_bumps(s)

        return stim1_input, stim2_input, stim1_output, stim2_output

    def build_dataset(self):
        """
         Build the final dataset, combined with cd signal

         input_nm : visually guided saccade task (non-memory), with saccadic supression or without supression
         input_m  : memory guided saccade task

        """
        s1,s2,o1,o2 = self._dataset()
        o1[:,0:self.stiDelay,:] = 0.0 # no output at the beginning 50 ms
        o2[:,0:self.stiDelay,:] = 0.0
        input_amp = 1.0

        input_nm = np.stack((s1, s2), axis=0) * input_amp
        input_m = input_nm.copy()

        if self.gammaInput: ## use gamma function as inputs
          gammaInput = self._gammaInput()
          input_m = input_m* gammaInput[None,None,:,None]
          index = np.argmax(gammaInput)
          gammaInput[index:] = 1
          input_nm = input_nm * gammaInput[None,None,:,None]
        else: ## use step function as input
          input_m[:,:,self.stiDelay:,:] = 0.0  # memory


        input_m = torch.from_numpy(input_m) # to Pytorch tensor datatype
        input_nm = torch.from_numpy(input_nm)
        outputSti = np.stack((o1,o2),axis=0) # # concate the right and left output patterns together
        outputSti = torch.from_numpy(outputSti) # to Pytorch tensor datatype

        # get and concate cd signal
        cd = self._getcd() # get the cd signal
        if self.input_pattern == 0: # memory guided
            inputSti = input_m.unsqueeze(0)
        if self.input_pattern == 1: # visually guided
            inputSti = input_nm.unsqueeze(0)
        if self.input_pattern == 2: # combined
            inputSti = torch.stack((input_m,input_nm),axis=0)

        inputSti = torch.cat((inputSti,cd),-1) # concate the cd and input
        return inputSti,outputSti


class predicStim(Dataset):
    def __init__(self, Ncut, Ntot, visualRange, sacon, input_pattern=0,
                 sigma=10.0, stiDelay=50, gammaInput=True, cd_step=True,
                 sacDur=50, sacAmp=25.0, startpos=None):

        self.Ncut = Ncut
        self.Ntot = Ntot
        self.Ntask = 2 if input_pattern == 2 else 1
        self.Ndirec = 2
        self.visualRange = visualRange
        self.sacon = sacon
        self.input_pattern = input_pattern
        self.gammaInput = gammaInput
        self.cd_step = cd_step
        self.sigma = sigma
        self.stiDelay = stiDelay
        self.sacDur = sacDur
        self.sacAmp = sacAmp

        offset = (self.Ntot - self.Ncut) // 2

        if startpos is None:
            self.startpos = np.arange(offset, offset + self.Ncut, 1)
        else:
            self.startpos = np.asarray(startpos)

        self.Ncut = len(self.startpos)

        self.gaussian_dataset = gaussian_bump(
            N=self.Ntot,
            Ntask=self.Ntask,
            Ndirec=self.Ndirec,
            visualRange=self.visualRange,
            startpos=self.startpos,
            sacon=self.sacon,
            input_pattern=self.input_pattern,
            sigma=self.sigma,
            gammaInput=self.gammaInput,
            step_cd=self.cd_step,
            sacDur=self.sacDur,
            sacAmp=self.sacAmp
        )

        self.attPos = self.gaussian_dataset._getAttenPos()
        self._visInput, self._visOutput = self.gaussian_dataset.build_dataset()
    def __getitem__(self, idx):
        data_shape = np.array([self.Ntask, self.Ndirec, self.Ncut])

        taski, direi, posi = np.unravel_index(idx, data_shape)

        if direi == 1:
            attPos = self.attPos
        else:
            attPos = self.Ntot - self.attPos

        # No offset here, because startpos was already limited before building
        visInput = self._visInput[taski, direi, posi]
        visOutput = self._visOutput[direi, posi]

        return visInput, visOutput, attPos

    def __len__(self):
        return self.Ncut * self.Ndirec * self.Ntask

class RNNNet(nn.Module):
    """Continuous-time RNN.

    Args:
        input_size1: Number of visual input neurons
        input_size2: Number of cd input neurons
        hidden_size: Number of hidden neurons
        attPos     : Position of attention modulation (same with the center of input gaussian bump)

    Inputs of the forward function:
        input: (seq_len, batch, input_size1+input_size2), network input
        attPos: (batch,1), attention modulation
        hidden: (batch, hidden_size), initial hidden activity
    """

    def __init__(self, input_size1, input_size2, hidden_size,
                 tau=30, dt=1, useAtt=False, useSup=True, W_att = 0.4, sigma_att = 15):
        super().__init__()

        # Dimensions
        self.input_size1 = input_size1      # number of visual units (pixels)
        self.input_size2 = input_size2      # number of CD channels (e.g., 2: left/right)
        self.hidden_size = hidden_size      # number of recurrent units (pixels)

        # Continuous-time dynamics
        self.tau = tau                      # time constant (ms)
        self.alpha = 1 if dt is None else dt / tau  # Euler step size (unitless)

        # Learnable CD-linked feedforward suppression
        self.k = nn.Parameter(torch.tensor(0.0))   # suppression gain (unitless)
        self.useSup = useSup

        # Recurrent connectivity:
        # combines CD-gated activity and static recurrent activity
        self.full_h2h = nn.Linear(
            hidden_size * (input_size2 + 1),
            hidden_size,
            bias=True
        )

        # Feedforward visual input (1D spatial convolution)
        self.input2h = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=5,
            stride=1,
            padding=2,
            bias=False
        )

        with torch.no_grad():
            self.input2h.weight.zero_()
            self.input2h.weight[0, 0, 2] = 1.0

        for param in self.input2h.parameters():
            param.requires_grad = False

        # Optional attention modulation
        self.W_atten = W_att                  # attention gain (unitless)
        self.sigma_atten = sigma_att               # attention width (pixels)
        self.useAtt = useAtt

        # Activation function
        self.ac_func = torch.relu           # firing-rate nonlinearity

        # Initialize parameters
        self.initial_parameters()

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def gaussian_atten(self, x):
        N = self.hidden_size
        device = x.device

        x = x.float().view(-1, 1)
        theta = torch.arange(N, device=device).float().view(1, -1)

        nd = torch.abs(theta - x)

        g = self.W_atten * torch.exp(
            -0.5 * nd**2 / self.sigma_atten**2
        )
        return g


    def init_hidden(self, input_shape):
        # initial function of hidden state
        batch_size = input_shape[1]
        return torch.zeros(batch_size, self.hidden_size)

    def initial_parameters(self):
        """
        Initialize network parameters with scaled uniform distributions
        to promote stable recurrent dynamics.
        """

        for m in self.modules():
            # if isinstance(m, nn.Conv1d):
            #     # Scale by receptive field size (fan-in)
            #     n = m.kernel_size[0] * m.out_channels
            #     m.weight.data.uniform_(
            #         -math.sqrt(1.0 / n),
            #         math.sqrt(1.0 / n)
            #     )

            if isinstance(m, nn.Linear):
                # Scale by recurrent population size
                m.weight.data.uniform_(
                    -math.sqrt(1.0 / self.hidden_size),
                    math.sqrt(1.0 / self.hidden_size)
                )


    def pos_max(self, hidden):
        """
        hidden: (batch, hidden_size)
        returns current bump max position: (batch, 1)
        """
        return torch.argmax(hidden, dim=1, keepdim=True).float()

    def recurrence(self, input, hidden, attPos=None, attention_scale=1.0):
        input1, input2 = input[:, :self.input_size1], input[:, -self.input_size2:]

        input1 = input1.unsqueeze(1).float()
        input2 = input2.float()

        input_act1 = self.input2h(input1).squeeze(1)

        # -------------------------
        # Decide attention center
        # -------------------------
        if self.useAtt:
            att_center = self.pos_max(hidden)

            attMod = self.gaussian_atten(att_center) * attention_scale
        else:
            attMod = None

        rec_ = []
        for i in range(input1.size(0)):
            h_ = hidden[i].view(self.hidden_size, 1)

            # Same place as your old implementation:
            # attention modulates recurrent hidden activity
            if self.useAtt:
                attMod_ = attMod[i].view(self.hidden_size, 1)
                h_ = (1 + attMod_) * h_

            tmp_h = h_.view(1, -1)

            h_cd = h_.repeat(1, self.input_size2)
            h_cd = h_cd.view(1, self.hidden_size * self.input_size2)

            input2_ = input2[i].view(1, self.input_size2)
            input2_ = input2_.repeat(1, self.hidden_size)

            r_ = torch.mul(h_cd, input2_)
            r_ = torch.cat((r_, tmp_h), dim=1)

            rec_.append(r_)

        rec_ = torch.cat(rec_, dim=0)
        rec = self.full_h2h(rec_)

        if self.useSup:
            CD_t = input2.sum(dim=1, keepdim=True)
            gate = 1.0 + self.k * CD_t
            input_act1 = gate * input_act1

        pre_activation = input_act1 + rec
        h_new = self.ac_func(
            hidden * (1 - self.alpha) +
            pre_activation * self.alpha
        )

        return h_new, rec

    def forward(self, input, attPos=None, hidden=None, attention_fade_time=None, attention_fade_sigma=20):
        if hidden is None:
            hidden = self.init_hidden(input.shape).to(input.device)

        output = []
        r_ = []

        for i in range(input.size(0)):
            attention_scale = 1.0
            if attention_fade_time is not None and i > attention_fade_time:
                attention_scale = math.exp(-0.5 * ((i - attention_fade_time) / attention_fade_sigma) ** 2)
            hidden, rec = self.recurrence(input[i], hidden, attPos=None, attention_scale=attention_scale)

            output.append(hidden)
            r_.append(rec)

        output = torch.cat(output, 0).view(input.size(0), *output[0].size())
        r_ = torch.cat(r_, 0).view(input.size(0), *output[0].size())

        return output, r_

# -------------------------
# Model / stimulus constants
# -------------------------
TOT_N = 100
N_CUT = 50
CD_SIZE = 2
HIDDEN_SIZE = 100
VISUAL_RANGE = 100
STI_DELAY = 50
SACCADE_ONSET = 160
SACCADE_DURATION = 50
SACCADE_OFFSET = SACCADE_ONSET + SACCADE_DURATION
SACCADE_AMPLITUDE = 25.0
VISUAL_SIGMA = 5
GAMMA_INPUT = False
STEP_CD = False

# -------------------------
# Unified figure settings
# -------------------------
RETINO_RANGE = (-50, 50)
TIME_TICK_STEP = 50
ACTIVITY_CLIM = (0.0, 1.0)   # same activity scale across map figures
PEAK_ACTIVITY_YLIM = (0.0, 1.0)
GAIN_YLIM = None
WEIGHT_YLIM = None
CMAP = "viridis"

FIG_SINGLE = (7, 4)
FIG_MAP_4 = (16, 4)
FIG_MAP_2 = (8, 4)

mpl.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.linewidth": 1.2,
    "lines.linewidth": 2.2,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

def save_figure(fig, path=None):
    if path is not None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path)

def make_dataset(input_pattern=1, startpos=None):
    # By default ALL evaluation uses novel half-grid centers:
    # 25.5, 26.5, ..., 73.5. The trained checkpoints are never retrained.
    if startpos is None:
        startpos = make_half_grid()
    startpos = np.asarray(startpos, dtype=float)
    return predicStim(
        Ncut=len(startpos), Ntot=TOT_N, visualRange=VISUAL_RANGE, sacon=SACCADE_ONSET,
        input_pattern=input_pattern, sigma=VISUAL_SIGMA, stiDelay=STI_DELAY,
        gammaInput=GAMMA_INPUT, cd_step=STEP_CD, sacDur=SACCADE_DURATION,
        sacAmp=SACCADE_AMPLITUDE, startpos=startpos
    )

def get_trial(dataset, task=0, direction=0, position=8):
    npos = len(dataset.startpos)
    idx = np.ravel_multi_index((task, direction, position), (dataset.Ntask, dataset.Ndirec, npos))
    vis_input, target, att_pos = dataset[idx]
    vis_input = vis_input.float().to(device).unsqueeze(1)
    target = target.float().to(device)
    return vis_input, target, att_pos, idx

def make_model(use_att=False, use_sup=False, W_att=0.8, sigma_att=15):
    return RNNNet(
        input_size1=TOT_N, input_size2=CD_SIZE, hidden_size=HIDDEN_SIZE,
        useAtt=use_att, useSup=use_sup, W_att=W_att, sigma_att=sigma_att
    ).to(device)

def load_model(checkpoint_path, use_att=False, use_sup=False, W_att=0.8, sigma_att=15, strict=True):
    model = make_model(use_att=use_att, use_sup=use_sup, W_att=W_att, sigma_att=sigma_att)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint, strict=strict)
    model.eval()
    return model

def run_model(model, vis_input, use_att=None, use_sup=None, attention_fade_time=None, attention_fade_sigma=20):
    old_att, old_sup = model.useAtt, model.useSup
    if use_att is not None:
        model.useAtt = use_att
    if use_sup is not None:
        model.useSup = use_sup
    with torch.no_grad():
        output, rec = model(
            vis_input,
            attention_fade_time=attention_fade_time,
            attention_fade_sigma=attention_fade_sigma
        )
    model.useAtt, model.useSup = old_att, old_sup
    return output, rec

def to_map(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    if x.ndim == 3:
        x = x[:, 0, :]
    return x

def make_half_grid():
    # Training centers are 25, 26, ..., 74; these lie exactly between them.
    return np.arange(25.5, 74.5, 1.0)

def _activity_limits(maps, clim=ACTIVITY_CLIM):
    if clim is not None:
        return clim
    return min(np.nanmin(m) for m in maps), max(np.nanmax(m) for m in maps)

def _format_time_axis(ax, T):
    rel_ticks = np.arange(
        math.ceil((-SACCADE_ONSET) / TIME_TICK_STEP) * TIME_TICK_STEP,
        T - SACCADE_ONSET,
        TIME_TICK_STEP
    )
    ax.set_yticks(rel_ticks + SACCADE_ONSET)
    ax.set_yticklabels(rel_ticks)
    ax.axhline(SACCADE_ONSET, color="white", linestyle="--", linewidth=1.3)
    ax.axhline(SACCADE_OFFSET, color="white", linestyle="--", linewidth=1.3)

def _format_retino_axis(ax):
    # Data columns 0..99 correspond conceptually to -50..+49 deg.
    ticks_deg = np.array([-50, -25, 0, 25, 49])
    ax.set_xticks(ticks_deg + 50)
    ax.set_xticklabels(ticks_deg)

def plot_activity_maps(maps, titles, clim=ACTIVITY_CLIM, figsize=None, save=None):
    maps = [to_map(m) for m in maps]
    vmin, vmax = _activity_limits(maps, clim)
    n = len(maps)
    if figsize is None:
        figsize = (4 * n, 4)
    fig, axes = plt.subplots(1, n, figsize=figsize, constrained_layout=True, squeeze=False)
    axes = axes.ravel()

    for j, (ax, data, title) in enumerate(zip(axes, maps, titles)):
        im = ax.imshow(data, aspect="auto", cmap=CMAP, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(title)
        ax.set_xlabel("Retinotopic position (deg)")
        _format_retino_axis(ax)
        _format_time_axis(ax, data.shape[0])
        if j == 0:
            ax.set_ylabel("Time from saccade onset (ms)")

    cbar = fig.colorbar(im, ax=axes, shrink=0.9)
    cbar.set_label("Activity")
    save_figure(fig, save)
    return fig, axes

def peak_activity(activity_map):
    activity_map = to_map(activity_map)
    t = np.arange(activity_map.shape[0])
    peak_pos = np.argmax(activity_map, axis=1)
    return activity_map[t, peak_pos], peak_pos

def plot_peak_activity(series, labels, ylim=PEAK_ACTIVITY_YLIM, save=None):
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    for y, label in zip(series, labels):
        time_rel = np.arange(len(y)) - SACCADE_ONSET
        ax.plot(time_rel, y, label=label)
    ax.axvline(0, color="0.35", linestyle="--", linewidth=1.3)
    ax.axvline(SACCADE_DURATION, color="0.35", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Time from saccade onset (ms)")
    ax.set_ylabel("Peak activity")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, save)
    return fig, ax

def percent_gain(with_condition, baseline, threshold=0.05):
    with_condition = np.asarray(with_condition)
    baseline = np.asarray(baseline)
    gain = np.full_like(with_condition, np.nan, dtype=float)
    valid = baseline > threshold
    gain[valid] = (with_condition[valid] - baseline[valid]) / baseline[valid] * 100
    return gain

def plot_gain(gain, label="Gain", ylim=GAIN_YLIM, save=None):
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    time_rel = np.arange(len(gain)) - SACCADE_ONSET
    ax.plot(time_rel, gain, label=label)
    ax.axhline(0, color="0.35", linewidth=1)
    ax.axvline(0, color="0.35", linestyle="--", linewidth=1.3)
    ax.axvline(SACCADE_DURATION, color="0.35", linestyle="--", linewidth=1.3)
    ax.set_xlabel("Time from saccade onset (ms)")
    ax.set_ylabel("Gain (%)")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, save)
    return fig, ax

def suppression_trace(vis_input, k_value):
    cd = vis_input[:, 0, -CD_SIZE:].detach().cpu().numpy()
    cd_signal = cd.sum(axis=1)
    factor = 1.0 + k_value * cd_signal
    visual = vis_input[:, 0, :TOT_N].detach().cpu().numpy()
    raw_strength = visual.max(axis=1)
    suppressed_strength = factor * raw_strength
    return cd_signal, factor, raw_strength, suppressed_strength

def plot_suppression(vis_input, k_value, save=None):
    cd, factor, raw, suppressed = suppression_trace(vis_input, k_value)
    time_rel = np.arange(len(cd)) - SACCADE_ONSET
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True, constrained_layout=True)

    axes[0].plot(time_rel, cd, label="CD signal")
    axes[0].plot(time_rel, factor, label="Suppression factor")
    axes[0].set_ylabel("Magnitude")
    axes[0].legend(frameon=False)

    axes[1].plot(time_rel, raw, label="Visual input")
    axes[1].plot(time_rel, suppressed, label="After suppression")
    axes[1].set_xlabel("Time from saccade onset (ms)")
    axes[1].set_ylabel("Input strength")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.axvline(0, color="0.35", linestyle="--", linewidth=1.3)
        ax.axvline(SACCADE_DURATION, color="0.35", linestyle="--", linewidth=1.3)

    save_figure(fig, save)
    return fig, axes

from pathlib import Path
from collections.abc import Mapping

EPOCHS = [120, 240, 480, 880]
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "results")).expanduser().resolve()
MODEL_CONFIG = {
    "suppression": {"enabled": True, "folder": RESULTS_ROOT / "cpkt_suppression_pers",
                    "input_pattern": 1, "paths": None},
    "attention_transient": {"enabled": True, "folder": RESULTS_ROOT / "cpkt_attention_trans",
                            "input_pattern": 0, "paths": None},
    "full": {"enabled": True, "folder": RESULTS_ROOT / "cpkt_full",
             "input_pattern": 2, "paths": None},
}
# Checkpoint names concatenate the training input mode and zero-based epoch.
# Example override (provide every selected epoch):
# MODEL_CONFIG["full"]["paths"] = {120: "/path/rnn-2120.pt", ...}
TRIAL_TASK, TRIAL_DIRECTION, TRIAL_POSITION = 0, 0, 8
W_ATT, SIGMA_ATT = 0.8, 15
GRID_CLIM = ACTIVITY_CLIM  # (0, 1); None uses a common data-derived range
SAVE_DIR = Path(os.environ.get("FIGURES_ROOT", "figures")) / "epoch_manipulations"

# Settings from the original notebook; ON/OFF varies only the named mechanism.
EXPERIMENTS = {
    "suppression": [dict(label="Suppression", input_pattern=1, toggle="suppression",
                         use_att=False, use_sup=True)],
    "attention_transient": [dict(label="Attention", input_pattern=0, toggle="attention",
                                 use_att=True, use_sup=False)],
    "full": [dict(label="Attention (transient input)", input_pattern=0, toggle="attention",
                  use_att=True, use_sup=False),
             dict(label="Suppression (persistent input)", input_pattern=1, toggle="suppression",
                  use_att=True, use_sup=True)],
}

def resolve_all_checkpoints():
    if not EPOCHS or any(isinstance(e, bool) or not isinstance(e, (int, np.integer)) or e < 0 for e in EPOCHS):
        raise ValueError("EPOCHS must be a nonempty list of nonnegative integers.")
    if len(set(EPOCHS)) != len(EPOCHS):
        raise ValueError("Duplicate epoch labels.")
    resolved, missing = {}, []
    for family, config in MODEL_CONFIG.items():
        if not config["enabled"]:
            continue
        if config["paths"] is None and not Path(config["folder"]).expanduser().is_dir():
            # e.g. the persistent-input suppression model, not currently in results/
            print(f"Skipping {family}: folder not found ({config['folder']})")
            continue
        resolved[family] = []
        for epoch in sorted(EPOCHS):
            checkpoint_epoch = epoch
            if config["paths"] is not None:
                if epoch not in config["paths"]:
                    raise ValueError(f"{family}: no explicit path for epoch {epoch}.")
                path = Path(config["paths"][epoch])
            else:
                path = Path(config["folder"]).expanduser() / f"rnn-{config['input_pattern']}{checkpoint_epoch}.pt"
            path = path.expanduser().resolve()
            if not path.is_file():
                missing.append(f"{family}, epoch {epoch}: {path}")
            resolved[family].append(dict(epoch=epoch, checkpoint_epoch=checkpoint_epoch, path=path))
        if len({c["path"] for c in resolved[family]}) != len(EPOCHS):
            raise ValueError(f"{family}: multiple epochs use the same file.")
    if not resolved:
        raise ValueError("Enable at least one model family.")
    if missing:
        raise FileNotFoundError("Missing checkpoint files:\n" + "\n".join(missing))
    return resolved


def load_manipulation_model(path):
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, Mapping):
        for key in ("model_state_dict", "state_dict"):
            if key in state:
                state = state[key]
                break
    if not isinstance(state, Mapping):
        raise TypeError(f"Expected a state dictionary: {path}")
    model = make_model(use_att=False, use_sup=False, W_att=W_ATT, sigma_att=SIGMA_ATT)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def evaluate_manipulations(resolved):
    # Build each stimulus once and reuse it across models and epochs.
    patterns = {exp["input_pattern"] for family in resolved for exp in EXPERIMENTS[family]}
    trials = {}
    for pattern in sorted(patterns):
        dataset = make_dataset(input_pattern=pattern)
        trials[pattern] = get_trial(dataset, task=TRIAL_TASK, direction=TRIAL_DIRECTION,
                                   position=TRIAL_POSITION)[:2]
    results, records = {}, []
    for family, checkpoints in resolved.items():
        results[family] = []
        for checkpoint in checkpoints:
            epoch, path = checkpoint["epoch"], checkpoint["path"]
            try:
                model = load_manipulation_model(path)
                for exp in EXPERIMENTS[family]:
                    vis_input, target = trials[exp["input_pattern"]]
                    row = dict(epoch=epoch, label=exp["label"], toggle=exp["toggle"],
                               input=to_map(vis_input[:, 0, :TOT_N]).copy(),
                               target=to_map(target).copy())
                    for condition, enabled in [("on", True), ("off", False)]:
                        use_att = enabled if exp["toggle"] == "attention" else exp["use_att"]
                        use_sup = enabled if exp["toggle"] == "suppression" else exp["use_sup"]
                        # The original forward initializes hidden activity to zero each call.
                        output, rec = run_model(model, vis_input, use_att=use_att, use_sup=use_sup)
                        activity = to_map(output).copy()
                        if activity.shape != row["target"].shape or not np.isfinite(activity).all():
                            raise ValueError("Invalid output shape or nonfinite activity.")
                        row[condition] = activity
                        records.append(dict(model_family=family, epoch=epoch, experiment=exp["label"],
                                            condition=condition.upper(), use_att=use_att, use_sup=use_sup,
                                            checkpoint_path=str(path), checkpoint_epoch=checkpoint["checkpoint_epoch"],
                                            trial_mse=float(np.mean((activity-row["target"])**2)),
                                            learned_k=float(model.k.detach().cpu().item())))
                        del output, rec
                    results[family].append(row)
                del model
            except Exception as exc:
                raise RuntimeError(f"{family}, epoch {epoch}, {path}: {exc}") from exc
            print(f"Evaluated {family}, epoch {epoch}")
    return results, pd.DataFrame.from_records(records)


def common_activity_limits(results, clim):
    if clim is not None:
        return clim
    return (0.0, max(float(np.max(row[key])) for rows in results.values()
                     for row in rows for key in ("input", "target", "on", "off")))


def plot_manipulation_grid(rows, title, clim, save=None):
    fig, axes = plt.subplots(len(rows), 4, figsize=(18, 4 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for i, row in enumerate(rows):
        mechanism = row["toggle"].capitalize()
        titles = ["Input", "Desired output", mechanism + " ON", mechanism + " OFF"]
        for j, key in enumerate(("input", "target", "on", "off")):
            ax, data = axes[i, j], row[key]
            im = ax.imshow(data, aspect="auto", origin="upper", cmap=CMAP,
                           vmin=clim[0], vmax=clim[1])
            ax.set_title(titles[j])
            _format_retino_axis(ax)
            _format_time_axis(ax, data.shape[0])
            if j == 0:
                ax.set_ylabel(f"Epoch {row['epoch']} · {mechanism}\nTime from saccade onset (ms)")
            if i == len(rows)-1:
                ax.set_xlabel("Retinotopic position (deg)")
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02).set_label("Activity")
    save_figure(fig, save)
    return fig, axes


def plot_full_model_grid(rows, title, clim, save=None):
    """One row per epoch with attention and suppression ON/OFF outputs only."""
    grouped = {}
    for row in rows:
        group = grouped.setdefault(row["epoch"], {})
        if row["toggle"] in group:
            raise ValueError(f"Duplicate {row['toggle']} result for epoch {row['epoch']}.")
        group[row["toggle"]] = row
    epochs = sorted(grouped)
    if not epochs:
        raise ValueError("No full-model results to plot.")
    for epoch in epochs:
        if set(grouped[epoch]) != {"attention", "suppression"}:
            raise ValueError(f"Epoch {epoch} needs both attention and suppression results.")
    titles = ["Attention ON", "Attention OFF", "Suppression ON", "Suppression OFF"]
    fig, axes = plt.subplots(len(epochs), 4, figsize=(18, 4 * len(epochs)),
                             squeeze=False, constrained_layout=True)
    for i, epoch in enumerate(epochs):
        att, sup = grouped[epoch]["attention"], grouped[epoch]["suppression"]
        maps = [att["on"], att["off"], sup["on"], sup["off"]]
        for j, (data, label) in enumerate(zip(maps, titles)):
            ax = axes[i, j]
            im = ax.imshow(data, aspect="auto", origin="upper", cmap=CMAP,
                           vmin=clim[0], vmax=clim[1])
            if i == 0:
                ax.set_title(label)
            _format_retino_axis(ax)
            _format_time_axis(ax, data.shape[0])
            if j == 0:
                ax.set_ylabel(f"Epoch {epoch}\nTime from saccade onset (ms)")
            if i == len(epochs)-1:
                ax.set_xlabel("Retinotopic position (deg)")
    fig.suptitle(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02).set_label("Activity")
    save_figure(fig, save)
    return fig, axes

if __name__ == "__main__":
    resolved_checkpoints = resolve_all_checkpoints()  # preflight all files before inference
    for family, checkpoints in resolved_checkpoints.items():
        print(family)
        print(pd.DataFrame(checkpoints).to_string(index=False))
    results, summary = evaluate_manipulations(resolved_checkpoints)
    shared_clim = common_activity_limits(results, GRID_CLIM)
    print("Shared activity limits:", shared_clim)
    output_dir = None if SAVE_DIR is None else Path(SAVE_DIR).expanduser()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    figure_titles = {"suppression": "Suppression-trained model: suppression ON / OFF",
                     "attention_transient": "Attention-transient model: attention ON / OFF",
                     "full": "Full model: Panel A across epochs"}
    figures = {}
    for family, rows in results.items():
        save = None if output_dir is None else output_dir / f"{family}_by_epoch.png"
        plotter = plot_full_model_grid if family == "full" else plot_manipulation_grid
        figures[family] = plotter(rows, figure_titles[family], shared_clim, save=save)
        plt.close(figures[family][0])
    if output_dir is not None:
        summary.to_csv(output_dir / "checkpoint_manipulation_summary.csv", index=False)
    print(summary.to_string(index=False))
