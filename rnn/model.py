"""Derived from Model Training Code.ipynb, cells 4 and 6; numerical model preserved from source notebook."""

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
        input_nm = np.stack((s1,s2),axis=0)  # concate the right and left input patterns together
        input_m  = input_nm.copy()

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
            inputSti = torch.stack((input_m,input_m),axis=0)
        if self.input_pattern == 1: # visually guided
            inputSti = torch.stack((input_nm,input_nm),axis=0)
        if self.input_pattern == 2: # combined
            inputSti = torch.stack((input_m,input_nm),axis=0)

        inputSti = torch.cat((inputSti,cd),-1) # concate the cd and input
        return inputSti,outputSti


class predicStim(Dataset):
    """
    Dataset wrapper for PyTorch.

    This version directly builds only the symmetric middle Ncut positions,
    instead of building all Ntot positions and cutting later.
    """

    def __init__(
        self,
        Ncut,
        Ntot,
        visualRange,
        sacon,
        input_pattern=0,
        sigma=10.0,
        stiDelay=50,
        gammaInput=True,
        cd_step=True,
        sacDur=50,
        sacAmp=25.0
    ):
        self.Ncut = Ncut
        self.Ntot = Ntot
        self.Ntask = 2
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

        # Symmetric middle positions
        offset = (self.Ntot - self.Ncut) // 2
        self.startpos = np.arange(offset, offset + self.Ncut, 1)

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
