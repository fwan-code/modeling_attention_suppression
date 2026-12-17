"""CANN1D with RNN-style dynamic attention.

Extends cann/model.py (the original notebook model, kept unchanged). With the
default attMode="fixed" this class is numerically identical to the original.

Additions:
    attMode="dynamic": at each step a Gaussian gain centered on the most active
        unit of r(t-1) scales the activity entering the recurrence, as in
        RNNNet (rnn/model.py). The stored rate r and the visual input are not
        scaled.
    attScope="full": gain on all recurrent input, J(t) @ [(1 + g) * r].
    attScope="sym" : gain on the symmetric recurrence only,
        Jsym @ [(1 + g) * r] - CD * Jasy @ r.
    sacAmp is read from args (default 25), so the "fixed" attention mode no
        longer references an undefined global.
"""

import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy.stats import gamma as gammaFn
import pdb
from scipy.signal import find_peaks


class CANN1D:
    """
    One-dimensional Continuous Attractor Neural Network (CANN).

    The network represents visual space using a population of units with
    receptive-field centers distributed along a 1D spatial axis.

    The network dynamics include:
        1. Local recurrent excitation and broader inhibition (Mexican-hat connectivity)
        2. Corollary-discharge (CD)-dependent asymmetric connectivity
        3. Saccadic suppression
        4. External visual input
        5. Optional attentional modulation

    During a simulated saccade, the CD signal introduces asymmetric recurrent
    connectivity, causing the activity bump to shift across the neural population.
    """

    def __init__(self, args):

        # ============================================================
        # Spatial grid
        # ============================================================

        self.totX = args.totX                 # Total visual-space range (deg)
        self.halfX = int(self.totX / 2)
        self.Nx = args.Nx                     # Number of neural units
        self.dx = self.totX / self.Nx         # Spatial resolution (deg/unit)

        # Preferred retinal position / receptive-field center of each unit.
        # The fovea is located at x = 0.
        self.xs = np.arange(-self.halfX, self.halfX, self.dx)

        self.x0 = args.x0                     # Initial retinal position of stimulus (deg)
        self.e0 = args.e0                     # Initial eye position relative to screen center


        # ============================================================
        # Temporal grid
        # ============================================================

        self.totT = args.totT                 # Total simulation time (ms)
        self.halfT = int(args.totT / 2)
        self.dt = args.dt                     # Simulation time step (ms)
        self.tau = args.tau                   # Neural time constant (ms)
        self.Nt = int(self.totT / self.dt)    # Number of simulation steps

        self.ts = np.arange(0, self.totT, self.dt)

        # Saccade timing
        self.sacDur = args.sacDur
        self.halfSacDur = args.sacDur // 2
        self.sacOn = args.sacOn
        self.sacOff = self.sacOn + self.sacDur

        # Time relative to saccade onset
        self.tt = self.ts - self.sacOn

        self.probeOn = args.probeOn
        self.respDelay = args.respDelay       # Retinal-to-LIP response delay (ms)


        # ============================================================
        # Recurrent connectivity parameters
        # ============================================================

        self.excSigma = args.excSigma         # Width of recurrent excitation
        self.inhSigma = args.inhSigma         # Width of recurrent inhibition
        self.excAmp = args.excAmp             # Excitatory connection strength
        self.inhAmp = args.inhAmp             # Inhibitory connection strength

        self.inputSigma = args.inputSigma     # Spatial width of external stimulus
        self.inputAmp = args.inputAmp         # External stimulus amplitude


        # ============================================================
        # Symmetric recurrent connectivity
        # ============================================================

        # Gaussian local excitation
        self.Exc = self.excAmp * self._conn_sym(self.excSigma)

        # Broader Gaussian inhibition
        self.Inh = self.inhAmp * self._conn_sym(self.inhSigma)

        # Mexican-hat connectivity:
        #
        # J_sym(x, x') = J_exc(x, x') - J_inh(x, x')
        #
        # This connectivity supports a localized and self-sustaining
        # activity bump.
        self.Jsym = self.Exc - self.Inh


        # ============================================================
        # Asymmetric recurrent connectivity
        # ============================================================

        # The asymmetric component is approximated using the first
        # spatial derivative of the symmetric Gaussian connectivity.
        #
        # When multiplied by the CD signal, this component pushes the
        # neural activity bump along the spatial map.

        self.dExc_dx = self.excAmp * self._conn_asy(self.excSigma)
        self.dInh_dx = self.inhAmp * self._conn_asy(self.inhSigma)

        # Currently only the derivative of excitation is used.
        self.Jasy = self.dExc_dx
        # Alternative:
        # self.Jasy = self.dExc_dx - self.dInh_dx


        # ============================================================
        # Network state variables
        # ============================================================

        self.u = np.zeros(self.Nx)             # Membrane-potential-like state
        self.r = np.zeros(self.Nx)             # Firing-rate activity
        self.input = np.zeros(self.Nx)         # External visual input


        # ============================================================
        # Corollary discharge (CD)
        # ============================================================

        self.cdSigma = args.cdSigma            # Temporal width of CD signal
        self.cdAmp = args.cdAmp                # Maximum CD amplitude
        self.cdShift = args.cdShift            # Temporal shift of CD peak

        # Time-varying CD signal
        self.cd = self._set_cd(self.cdAmp, self.cdSigma)


        # ============================================================
        # Saccadic suppression
        # ============================================================

        self.cdk = args.cdk

        # Visual input is attenuated when the CD signal is strong.
        self.suppress = self._set_sacsupress(self.cd, self.cdk)


        # ============================================================
        # Temporal response kernel
        # ============================================================

        # Gamma distribution can be used to generate a delayed,
        # temporally extended sensory response.
        self.gammaShape = args.gammaShape
        self.gammaScale = args.gammaScale

        # Mode of a gamma distribution:
        # (shape - 1) * scale
        self.gammaPeakT = (self.gammaShape - 1) * self.gammaScale

        self.gammaFunc = gammaFn.pdf


        # ============================================================
        # Attention
        # ============================================================

        self.attSigma = args.attSigma          # Width of attentional field
        self.attAmp = args.attAmp              # Strength of attention

        # Attention mode:
        #   "fixed"   : original notebook behavior (fixed loci, off around
        #               the saccade, gain applied to r in place)
        #   "dynamic" : RNN-style attention. At each step a Gaussian gain
        #               centered on the most active unit of r(t-1) scales
        #               the activity entering the recurrence only:
        #               J(t) @ [(1 + g(t)) * r]. The stored rate r and the
        #               visual input are left unscaled (as in RNNNet).
        self.attMode = getattr(args, "attMode", "fixed")
        if self.attMode not in ("fixed", "dynamic"):
            raise ValueError("attMode must be 'fixed' or 'dynamic'")
        self.attGain = np.ones(self.Nx)        # last applied gain (dynamic mode)

        # Which recurrent pathway the dynamic gain scales:
        #   "full" : J(t) @ [(1+g) r]            (direct analogue of RNNNet)
        #   "sym"  : Jsym @ [(1+g) r] - CD * Jasy @ r
        #            (attention sustains the bump; CD-driven shift unscaled)
        self.attScope = getattr(args, "attScope", "full")
        if self.attScope not in ("full", "sym"):
            raise ValueError("attScope must be 'full' or 'sym'")

        # Saccade amplitude, used only by the "fixed" attention loci.
        self.sacAmp = getattr(args, "sacAmp", 25.0)

        # Attention is turned off around the saccade ("fixed" mode only).
        self.noAttInd1 = int((self.sacOn - 100) / self.dt)
        self.noAttInd2 = int((self.sacOff + 100) / self.dt)


    def _conn_sym(self, sigma):
        """
        Construct symmetric recurrent connectivity.

        Each pair of units is connected according to a Gaussian function
        of the distance between their receptive-field centers:

            J(x_i, x_j) = exp[-0.5 * ((x_i - x_j) / sigma)^2]

        The Gaussian is unnormalized and has peak value 1.
        """

        Jxx = np.zeros((self.Nx, self.Nx))

        for i in range(self.Nx):
            for j in range(self.Nx):
                Jxx[i][j] = np.exp(
                    -0.5 * np.square((self.xs[i] - self.xs[j]) / sigma)
                )

        return Jxx


    def _conn_asy(self, sigma):
        """
        Construct asymmetric connectivity from the first spatial
        derivative of a Gaussian connectivity profile.

        For a Gaussian J(x_i, x_j), the derivative is proportional to:

            -J(x_i, x_j) * (x_j - x_i) / sigma^2

        This asymmetric component can shift the position of an activity
        bump when weighted by the corollary-discharge signal.
        """

        Jax = np.zeros((self.Nx, self.Nx))
        Jxx = self._conn_sym(sigma)

        for i in range(self.Nx):
            for j in range(self.Nx):
                Jax[i][j] = (
                    -Jxx[i][j]
                    * (self.xs[j] - self.xs[i])
                    / (sigma ** 2)
                )

        return Jax



    def _set_cd(self, cdAmp, cdSigma):
        """
        Generate a Gaussian CD signal centered at the saccade midpoint.

        CD(t) = cdAmp * exp(-0.5 * ((t - t_peak) / cdSigma)^2)

        t_peak = (saccade onset + saccade offset) / 2 + cdShift
        """

        cd_peak_time = (self.sacOn + self.sacOff) / 2 + self.cdShift

        z = np.exp(
            -0.5 * ((self.ts - cd_peak_time) / cdSigma) ** 2
        )

        return z * cdAmp


    def _set_sacsupress(self, cd, cdk):
        """
        Convert the corollary-discharge signal into a multiplicative
        saccadic-suppression signal.

        suppression(t) = 1 / (1 + k * |CD(t)|)

        suppress = 1 means no suppression.
        Values below 1 attenuate visual input.
        """

        self.suppress = 1.0 / (1 + cdk * np.abs(cd))

        return self.suppress


    def set_gaussianInput(self, Amp, x0):
        """
        Create a spatial Gaussian stimulus that remains present
        throughout the entire simulation.
        """

        # [] creates a 2D array with one time point so it can be repeated.
        gs = [self._gaussianBump(Amp, x0)]

        self.input = np.repeat(gs, self.Nt, axis=0)

        return self.input


    def _gaussianBump(self, Amp, x0):
        """
        Generate a Gaussian spatial input centered at x0.

            I(x) = Amp * exp[-0.5 * ((x - x0) / sigma_input)^2]
        """

        gs = Amp * np.exp(
            -0.5 * np.square((self.xs - x0) / self.inputSigma)
        )

        return gs


    def set_gammaInput(self, loc, shape, scale):
        """
        Generate a gamma-shaped temporal response.

        Parameters
        ----------
        loc : float
            Temporal delay before the response begins.
        shape : float
            Shape parameter of the gamma distribution.
        scale : float
            Scale parameter of the gamma distribution.

        The temporal response is normalized so its maximum equals 1.
        """

        amp = self.gammaFunc(self.ts, shape, loc, scale)

        if np.max(amp) != 0:
            amp = amp / np.max(amp)
        else:
            print("set_gammaInput: max(amp) is 0")

        self.gamma = amp

        return self.gamma


    def setAtt(self, locus, Amp, sigma):
        """
        Generate a spatial multiplicative attention field.

        Attention increases neural responses around `locus`:

            Att(x) = 1 + A * exp[-0.5 * ((x - locus) / sigma)^2]

        A value of 1 corresponds to no attentional modulation.
        """

        att = 1 + Amp * np.exp(
            -0.5 * np.square((self.xs - locus) / sigma)
        )

        return att


    def relu_r_or_u(self, u):
        """
        Rectified-linear activation function.

            r = max(0, u)

        Written here as:
            0.5 * (u + |u|)
        """

        r = 0.5 * (u + np.abs(u))

        return r


    def set_boxInput(self, Amp, x0, input_on=0, input_off=50):
        """
        Create a spatial Gaussian stimulus with a hard temporal window.

        The stimulus is fully ON between input_on and input_off and
        completely OFF otherwise. Unlike set_gammaInput(), there is no
        gradual gamma-shaped temporal response.
        """

        # Spatial profile of the stimulus
        spatial_bump = self._gaussianBump(Amp, x0)

        # Initialize input as zero at every time and spatial position
        self.input = np.zeros((self.Nt, self.Nx))

        # Convert stimulus onset/offset times into array indices
        on_ind = int(input_on / self.dt)
        off_ind = int(input_off / self.dt)

        # Turn stimulus on during the requested temporal interval
        self.input[on_ind:off_ind, :] = spatial_bump

        return self.input


    def cann_step(self, i):
        """
        Advance the CANN by one simulation time step.

        Network dynamics:

            tau * du/dt =
                -u
                + J(t) r
                + I(t)

        where

            J(t) = J_sym - CD(t) * J_asy

        The CD-dependent asymmetric connectivity shifts the activity bump.
        External visual input is simultaneously modulated by saccadic
        suppression.
        """

        # CD dynamically changes recurrent connectivity.
        # When CD = 0, connectivity is purely symmetric.
        self.Jxx = self.Jsym - self.cd[i] * self.Jasy

        # Activity that enters the recurrence
        r_rec = self.r
        if self.attMode == "dynamic" and self.attAmp != 0:
            # Center on the most active unit of the previous step
            # (same as RNNNet.pos_max + gaussian_atten).
            center = self.xs[np.argmax(self.r)]
            g = self.attAmp * np.exp(
                -0.5 * np.square((self.xs - center) / self.attSigma)
            )
            self.attGain = 1 + g
            r_rec = self.attGain * self.r

        # Recurrent input
        if r_rec is not self.r and self.attScope == "sym":
            rec = (np.dot(self.Jsym, r_rec)
                   - self.cd[i] * np.dot(self.Jasy, self.r))
        else:
            rec = np.dot(self.Jxx, r_rec)

        # Euler integration of the neural dynamics
        self.u = self.u + (
            -self.u                                  # Passive decay
            + rec                                    # Recurrent input
            + self.input[i] * self.suppress[i]      # External visual input
        ) * self.dt / self.tau

        # Convert internal state into firing rate
        self.r = self.relu_r_or_u(self.u)

        # Optional multiplicative attentional modulation ("fixed" mode)
        if self.attMode == "fixed" and self.attAmp != 0:

            # Before the peri-saccadic suppression period,
            # attention is located at the first attentional locus.
            if i < self.noAttInd1:
                self.r = self.r * self.att1

            # After the peri-saccadic period,
            # attention moves to the second attentional locus.
            elif i > self.noAttInd2:
                self.r = self.r * self.att2


    def pos_max(self):
        """
        Estimate represented position using the location of the
        most active neuron.
        """

        max_index = np.argmax(self.r)
        max_x = self.xs[max_index]

        return max_x


    def centerOfMass(self, x, r):
        """
        Estimate the center of the population activity bump.

        center = sum_x [r(x) * x] / sum_x r(x)

        This gives a continuous estimate of represented position rather
        than simply choosing the maximally active neuron.
        """

        x_r = r * x
        tmp = r.sum()

        if tmp != 0:
            center = x_r.sum() / tmp
        else:
            center = np.nan
            print("centerOfMass: denominator is 0.")

        return center


    def runCann(self, input_on=0, input_off=50):
        """
        Run one complete CANN simulation.

        The procedure is:

            1. Construct the external visual stimulus.
            2. Construct attentional fields, if attention is enabled.
            3. Reset network activity.
            4. Simulate the network through time.
            5. Save the population activity at every time step.
            6. Estimate the final represented position from the
               center of mass of the final activity bump.
        """

        # ------------------------------------------------------------
        # External visual input
        # ------------------------------------------------------------

        self.set_boxInput(
            self.inputAmp,
            self.x1,
            input_on=input_on,
            input_off=input_off
        )


        # ------------------------------------------------------------
        # Attention
        # ------------------------------------------------------------

        if self.attMode == "fixed" and self.attAmp != 0:

            # Pre-saccadic attentional field
            self.att1 = self.setAtt(
                self.sacAmp,
                self.attAmp,
                self.attSigma
            )

            # Post-saccadic attentional field
            self.att2 = self.setAtt(
                0,
                self.attAmp,
                self.attSigma
            )


        # ------------------------------------------------------------
        # Reset network state
        # ------------------------------------------------------------

        self.u = np.zeros(self.Nx)
        self.r = np.zeros(self.Nx)


        # Store population activity r(x,t) throughout the simulation
        self.snapshots = np.zeros((self.Nt, self.Nx))


        # ------------------------------------------------------------
        # Simulate network dynamics
        # ------------------------------------------------------------

        for i in range(self.Nt):

            self.cann_step(i)

            # Save population activity at this time point
            self.snapshots[i] = self.r


        # ------------------------------------------------------------
        # Decode final represented position
        # ------------------------------------------------------------

        self.endPos = self.centerOfMass(
            self.xs,
            self.snapshots[-1]
        )
