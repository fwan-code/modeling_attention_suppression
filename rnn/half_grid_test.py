"""Derived from Half_Grid_Test_MSE.ipynb; numerical model preserved from source notebook."""

import os
from pathlib import Path
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "results")).expanduser().resolve()
FIGURES_ROOT = Path(os.environ.get("FIGURES_ROOT", "figures")).expanduser().resolve()
from pathlib import Path
import json, re, math, hashlib, warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import gamma
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def display(value):
    print(value)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)


# CONFIGURATION — original paths preserved; change for your machine.
# RESULTS_ROOT configured by environment
OUTPUT_DIR = FIGURES_ROOT / 'half_grid_test_evaluation'
BATCH_SIZE = 64
# None evaluates all saved epochs. Example: [0, 40, 80, 120].
EPOCHS = None
# 'linear' matches the unified figures; 'log' matches the training notebook.
Y_SCALE = 'linear'
SHOW_LOGGED_HISTORY = True

# These flags are NOT stored in a state_dict. Verify them for each training run.
# Default pair corresponds to Figure 5. Enable other pairs as needed.
RUNS = [
    dict(name='Full (mixed)', folder='cpkt_full', pattern=2,
         use_att=True, use_sup=True, W_att=0.8, sigma_att=15, linestyle='-', enabled=True),
    dict(name='Baseline (mixed)', folder='cpkt_baseline_mix', pattern=2,
         use_att=False, use_sup=False, W_att=0.8, sigma_att=15, linestyle='--', enabled=True),
    dict(name='Suppression (persistent)', folder='cpkt_suppression_pers', pattern=1,
         use_att=False, use_sup=True, W_att=0.8, sigma_att=15, linestyle='-', enabled=False),
    dict(name='Baseline (persistent)', folder='cpkt_baseline_pers', pattern=1,
         use_att=False, use_sup=False, W_att=0.8, sigma_att=15, linestyle='--', enabled=False),
    # Attention settings follow the figures notebook's attention checkpoint loader.
    dict(name='Attention (memory)', folder='cpkt_attention_trans', pattern=0,
         use_att=True, use_sup=False, W_att=0.8, sigma_att=15, linestyle='-', enabled=False),
    dict(name='Baseline (memory)', folder='cpkt_baseline_trans', pattern=0,
         use_att=False, use_sup=False, W_att=0.8, sigma_att=15, linestyle='--', enabled=False),
]
TOT_N = 100
N_CUT = 50
CD_SIZE = 2
HIDDEN_SIZE = 100
VISUAL_RANGE = 100
STI_DELAY = 50
SACCADE_ONSET = 160
SACCADE_DURATION = 50
SACCADE_AMPLITUDE = 25.0
VISUAL_SIGMA = 5
GAMMA_INPUT = False
STEP_CD = False
# Dynamics from the original RNN constructor defaults:
TAU, DT = 30, 1

assert BATCH_SIZE > 0
assert Y_SCALE in ('linear', 'log')
ACTIVE_RUNS = [r for r in RUNS if r['enabled']]
assert ACTIVE_RUNS, 'Enable at least one run.'
assert len({r['name'] for r in ACTIVE_RUNS}) == len(ACTIVE_RUNS)
assert all(r['pattern'] in (0, 1, 2) for r in ACTIVE_RUNS)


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
      cd = torch.zeros(self.Ntask,self.Ndirec,self.N,self.tot_len,2)# torch.zeros(self.Ntask,self.Ndirec,self.N,self.tot_len,2)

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

    def recurrence(self, input, hidden, attPos=None):
        input1, input2 = input[:, :self.input_size1], input[:, -self.input_size2:]

        input1 = input1.unsqueeze(1).float()
        input2 = input2.float()

        input_act1 = self.input2h(input1).squeeze(1)

        # -------------------------
        # Decide attention center
        # -------------------------
        if self.useAtt:
            att_center = self.pos_max(hidden)

            attMod = self.gaussian_atten(att_center)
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

    def forward(self, input, attPos=None, hidden=None):
        if hidden is None:
            hidden = self.init_hidden(input.shape).to(input.device)

        output = []
        r_ = []

        for i in range(input.size(0)):
            hidden, rec = self.recurrence(input[i], hidden, attPos=None)

            output.append(hidden)
            r_.append(rec)

        output = torch.cat(output, 0).view(input.size(0), *output[0].size())
        r_ = torch.cat(r_, 0).view(input.size(0), *output[0].size())

        return output, r_


def make_half_grid():
    # Training centers are 25, 26, ..., 74; these lie exactly between them.
    return np.arange(25.5, 74.5, 1.0)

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


def discover_checkpoints(folder, pattern, epochs=None):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'Checkpoint folder missing: {folder}. Edit RESULTS_ROOT / RUNS or mount Drive.')
    found = {}
    for path in folder.glob('rnn-*.pt'):
        match = re.fullmatch(r'rnn-([012])(\d+)\.pt', path.name)
        if not match or int(match[1]) != pattern:
            continue
        epoch = int(match[2])
        if epoch in found:
            raise ValueError(f'Duplicate checkpoint epoch {epoch}: {found[epoch]} and {path}')
        found[epoch] = path
    if not found:
        raise FileNotFoundError(f'No rnn-{pattern}{{epoch}}.pt checkpoints in {folder}')
    if epochs is not None:
        missing = sorted(set(epochs) - found.keys())
        if missing:
            raise ValueError(f'{folder}: requested epochs not saved: {missing}')
        found = {e: p for e, p in found.items() if e in epochs}
    if not found:
        raise ValueError('The epoch selection is empty.')
    return sorted(found.items())

checkpoint_sets = {}
inventory = []
for run in ACTIVE_RUNS:
    pairs = discover_checkpoints(RESULTS_ROOT / run['folder'], run['pattern'], EPOCHS)
    checkpoint_sets[run['name']] = pairs
    for epoch, path in pairs:
        inventory.append(dict(run=run['name'], pattern=run['pattern'], epoch=epoch, checkpoint=str(path)))
inventory = pd.DataFrame(inventory)
display(inventory)
print('Checkpoints to evaluate:', len(inventory))


assert STEP_CD is False, 'Use the original smooth-CD setting for these half-grid trials.'
TEST_POSITIONS = make_half_grid()
assert np.array_equal(TEST_POSITIONS, np.arange(25.5, 74.5, 1.0))
assert len(TEST_POSITIONS) == 49
assert not np.isin(TEST_POSITIONS, np.arange(25, 75)).any()
loaders = {}
for pattern in sorted({r['pattern'] for r in ACTIVE_RUNS}):
    dataset = make_dataset(input_pattern=pattern, startpos=TEST_POSITIONS)
    assert len(dataset) == (196 if pattern == 2 else 98)
    x, y, _ = dataset[0]
    assert x.shape == (345, 102) and y.shape == (345, 100)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    loaders[pattern] = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  drop_last=False, num_workers=0)
    print(f'Pattern {pattern}: {len(dataset)} trials, {x.shape[0]} time points, {y.shape[1]} output neurons')
print('Half-grid centers:', TEST_POSITIONS)


def load_checkpoint_model(path, run):
    model = RNNNet(TOT_N, CD_SIZE, HIDDEN_SIZE, tau=TAU, dt=DT,
                   useAtt=run['use_att'], useSup=run['use_sup'],
                   W_att=run['W_att'], sigma_att=run['sigma_att']).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@torch.inference_mode()
def evaluate_mse(model, loader, delay=STI_DELAY):
    # Sum squared errors and element counts: do not average unequal batch means.
    sums = {'full': 0.0, 'post_delay': 0.0}
    counts = {'full': 0, 'post_delay': 0}
    n_trials = 0
    for stim, target, att_pos in loader:
        stim = stim.transpose(0, 1).to(device)  # same input dtype/axis order as training
        target = target.transpose(0, 1).to(device).float()
        # attPos is ignored by the original recurrence; attention follows hidden argmax.
        output, _ = model(stim)
        if output.shape != target.shape or not 0 <= delay < output.shape[0]:
            raise ValueError(f'Invalid output/target shape or loss window: {output.shape}, {target.shape}')
        # Float32 difference matches loss inputs; float64 accumulation limits rounding.
        squared_error = (output - target).double().square()
        if not torch.isfinite(squared_error).all():
            raise FloatingPointError('Non-finite output/loss: inspect this checkpoint.')
        for key, error in [('full', squared_error), ('post_delay', squared_error[delay:])]:
            sums[key] += error.sum().item()
            counts[key] += error.numel()
        n_trials += target.shape[1]
    if n_trials == 0:
        raise ValueError('Empty test loader')
    return dict(test_mse_full=sums['full']/counts['full'],
                test_mse_post_delay=sums['post_delay']/counts['post_delay'],
                n_trials=n_trials, n_elements_full=counts['full'],
                n_elements_post_delay=counts['post_delay'])

# Small arithmetic check: tests uneven final batches and the 50 ms exclusion.
class ZeroModel(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x), None
x_check = torch.zeros(3, 52, 1)
y_check = torch.ones_like(x_check)
y_check[:, 50:] = 2
check_loader = DataLoader(torch.utils.data.TensorDataset(x_check, y_check, x_check), batch_size=2)
check = evaluate_mse(ZeroModel(), check_loader)
assert np.isclose(check['test_mse_full'], (50 + 2*4)/52)
assert np.isclose(check['test_mse_post_delay'], 4)
assert check['n_trials'] == 3
print('MSE aggregation/window checks passed.')


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
rows = []
for run in ACTIVE_RUNS:
    for epoch, path in checkpoint_sets[run['name']]:
        model = load_checkpoint_model(path, run)
        scores = evaluate_mse(model, loaders[run['pattern']])
        rows.append(dict(run=run['name'], pattern=run['pattern'], epoch=epoch,
                         checkpoint=str(path), use_att=run['use_att'], use_sup=run['use_sup'],
                         W_att=run['W_att'], sigma_att=run['sigma_att'], **scores))
        print(f"{run['name']}, epoch {epoch}: full={scores['test_mse_full']:.7g}, "
              f"post-delay={scores['test_mse_post_delay']:.7g}")
        # Save progress after each successful checkpoint; never overwrite training histories.
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'half_grid_test_mse.csv', index=False)
        del model
results = pd.DataFrame(rows).sort_values(['run', 'epoch']).reset_index(drop=True)
results.to_csv(OUTPUT_DIR / 'half_grid_test_mse.csv', index=False)
manifest = dict(
    results_root=str(RESULTS_ROOT), runs=ACTIVE_RUNS, device=str(device),
    torch_version=str(torch.__version__), numpy_version=np.__version__,
    batch_size=BATCH_SIZE, test_positions=TEST_POSITIONS.tolist(),
    stimulus=dict(TOT_N=TOT_N, VISUAL_RANGE=VISUAL_RANGE, STI_DELAY=STI_DELAY,
                  SACCADE_ONSET=SACCADE_ONSET, SACCADE_DURATION=SACCADE_DURATION,
                  SACCADE_AMPLITUDE=SACCADE_AMPLITUDE, VISUAL_SIGMA=VISUAL_SIGMA,
                  GAMMA_INPUT=GAMMA_INPUT, STEP_CD=STEP_CD, cdSigma=60, Jcdm=0.97,
                  output_padding=85), dynamics=dict(tau=TAU, dt=DT),
    checkpoints=[dict(**r, size_bytes=Path(r['checkpoint']).stat().st_size,
                      sha256=hashlib.sha256(Path(r['checkpoint']).read_bytes()).hexdigest())
                 for r in inventory.to_dict('records')],
    mse_windows={'full': '[0:T]', 'post_delay': '[50:T]'},
    epoch_convention='zero-based; remove one leading input-pattern digit from filename')
(OUTPUT_DIR / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2))
display(results)
print('Saved results to:', OUTPUT_DIR)


mpl.rcParams.update({
    'font.size': 13, 'axes.labelsize': 14, 'axes.titlesize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 11,
    'axes.linewidth': 1.2, 'lines.linewidth': 2.2,
    'figure.dpi': 120, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})
patterns = sorted(results['pattern'].unique())
fig, axes = plt.subplots(len(patterns), 2, figsize=(14, 4.8*len(patterns)),
                         squeeze=False, constrained_layout=True)
pattern_labels = {0: 'Memory', 1: 'Persistent', 2: 'Mixed'}
for row, pattern in enumerate(patterns):
    runs_here = [r for r in ACTIVE_RUNS if r['pattern'] == pattern]
    for col, metric in enumerate(['test_mse_full', 'test_mse_post_delay']):
        ax = axes[row, col]
        history_plotted = False
        for run in runs_here:
            data = results[results['run'] == run['name']].sort_values('epoch')
            ax.plot(data['epoch'], data[metric], color='tab:red',
                    linestyle=run['linestyle'], linewidth=1.3, marker='o', markersize=3)
            history_path = RESULTS_ROOT / run['folder'] / 'mse_history.csv'
            if SHOW_LOGGED_HISTORY and history_path.is_file():
                history = pd.read_csv(history_path)
                column = ('validation_mse' if 'validation_mse' in history.columns else 'test_mse') if col == 0 else 'train_mse'
                if {'epoch', column}.issubset(history.columns):
                    history = history.sort_values('epoch')
                    ax.plot(history['epoch'], history[column],
                            color='0.55' if col == 0 else 'tab:blue',
                            linestyle=run['linestyle'], linewidth=1.3, marker='o', markersize=3)
                    history_plotted = True
                else:
                    warnings.warn(f'Missing epoch/{column} in {history_path}; skipping history.')
        handles = [Line2D([0], [0], color='black', linestyle=r['linestyle'],
                          linewidth=1.3, marker='o', markersize=3, label=r['name']) for r in runs_here]
        handles.append(Line2D([0], [0], color='tab:red', linewidth=1.3, marker='o',
                              markersize=3, label='Half-grid test'))
        if history_plotted:
            handles.append(Line2D([0], [0], color='0.55' if col == 0 else 'tab:blue',
                                  linewidth=1.3, marker='o', markersize=3,
                                  label='Validation (logged)' if col == 0 else 'Training (logged)'))
        ax.legend(handles=handles, frameon=False, loc='best')
        ax.set(xlabel='Epoch', ylabel='MSE', yscale=Y_SCALE,
               title=f"{pattern_labels[pattern]}: " + ('full trial (validation window)' if col == 0
                                                       else 't ≥ 50 ms (training window)'))
fig.savefig(OUTPUT_DIR / 'half_grid_test_mse.png')
fig.savefig(OUTPUT_DIR / 'half_grid_test_mse.pdf')
plt.show()
print('Figures saved to:', OUTPUT_DIR)
