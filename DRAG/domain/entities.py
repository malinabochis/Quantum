import numpy as np
from scipy.sparse import dia_matrix
from scipy.special import erf

class Constant:
    @staticmethod
    def h(): return 6.62607015e-34 # J*s

    @staticmethod
    def h_reduced(): return 6.62607015e-34 / (2 * np.pi)

    @staticmethod
    def h_natural_units(): return 1

    @staticmethod
    def e(): return 1.602176634e-19 # C

#
# @dataclass(frozen=True)
# class Constant:
#     h: float = 6.62607015e-34 # J*s
#     e: float = 1.602176634e-19 # C

class Notation:
    h = Constant.h()
    e = Constant.e()

    @classmethod
    def Phi_0(cls): return cls.h / (2 * cls.e)

    @classmethod
    def ng(cls, Cg, Vg): return (Cg * Vg) / (2 * cls.e)


# gate charge period = Vg necessary to change ng by 1
# delta_ng = Cg*delta_Vg/2e = 1 => gate_charge_period = 1/delta_Vg

class ExpData:
    def __init__(self, freq01=None, anh=None, ng=None, Cg=None, Vg=None, gate_charge_period=None, EJ=None, EC=None):
        self.freq01 = freq01 # GHz
        self.anh = anh # GHz
        self.ng = ng
        self.Cg = Cg
        self.Vg = Vg
        self.gate_charge_period = gate_charge_period
        self.EJ = EJ
        self.EC = EC

class Transmon:
    def __init__(self, **kwargs):
        self.exp_data = ExpData(**kwargs)
# ----------------------------------------------------
    @property
    def freq01(self): return self.exp_data.freq01

    @property
    def anh(self): return self.exp_data.anh

    @property
    def EC(self):
        if self.exp_data.EC is not None: return self.exp_data.EC
        else: return - 2.0 * np.pi * self.exp_data.anh  # EC = - alpha

    @property
    def EJ(self):
        if self.exp_data.EJ is not None: return self.exp_data.EJ
        else:
            freq01 = self.exp_data.freq01
            EC = self.EC
            return ((2.0 * np.pi * freq01 * Constant.h_natural_units() + EC) ** 2) / (8 * EC) # h_reduced has J*s units...

    @property
    def ng(self):
        if self.exp_data.ng is not None:
            return self.exp_data.ng
        else:
            Vg = self.exp_data.Vg
            gate_charge_period = self.exp_data.gate_charge_period
            if not gate_charge_period:
                raise ValueError("gate charge period cannot be 0")
            else:
                return Vg / gate_charge_period # + ng(Vg=0) ??? rezidual exp value
# ----------------------------------------------------
    @freq01.setter
    def freq01(self, value): self.exp_data.freq01 = value

    @anh.setter
    def anh(self, value): self.exp_data.anh = value

    @EJ.setter
    def EJ(self, value): self.exp_data.EJ = value

    @EC.setter
    def EC(self, value): self.exp_data.EC = value

    @ng.setter
    def ng(self, value):
        self.exp_data.ng = value
# ----------------------------------------------------
#     def TransmonPotential_FluxBasis(self):
#         EJ = self.EJ
#         N = 6000 # grid points !!HARDCODED
#         cosphi_op = np.zeros((N,N))
#
#
#
#     def TransmonPotential_FockBasis(self):
#         EJ = self.EJ

class TransmonHamiltonian:
    def __init__(self, transmon = None, charge_basis_size = 15): # TODO: check the optimal implicit value for charge_basis_size
        self.transmon = transmon
        self.charge_basis_size = charge_basis_size  # basis size is |n> a.k.a. number of Cooper pairs relative to the ground state of the superconducting island

    def UncoupledTransmon_Dia(self):
        """
        Constructs Transmon Hamiltonian using DIA sparse format.
        """
        EJ = self.transmon.EJ
        EC = self.transmon.EC
        ng = self.transmon.ng
        charge_basis_size = self.charge_basis_size

        n_basis = np.arange(-charge_basis_size, charge_basis_size + 1)
        D = len(n_basis) # matrix dimension

        diag_main = 4 * EC * (n_basis - ng) ** 2 # Diagonal: Electrostatic energy 4 * Ec * (n - ng)^2 on [n, n]

        # Off-diagonal: Josephson energy -EJ/2 on [n-1, n], [n, n+1]
        diag_off = np.full(D, -0.5 * EJ) # SciPy DIA necesită ca toate rândurile de date să aibă aceeași lungime D chiar dacă elementele de la capete vor fi ignorate pentru diagonalele secundare

        data = np.array([diag_off, diag_main, diag_off])
        offsets = np.array([-1, 0, 1])

        H_dia = dia_matrix((data, offsets), shape=(D, D))

        return H_dia

    def get_ChargeBasisOperators(self):
        charge_basis_size = self.charge_basis_size
        level = np.arange(-charge_basis_size, charge_basis_size+1)
        dim = len(level)
        # charge operator:
        ng = self.transmon.ng
        n = np.diag(level - ng) # takes the level - ng numbers and puts them on a diag of an otherwise empty (0) matrix
        # phase operator:
        e_iphi = np.zeros((dim,dim), dtype=complex)
        for i in range(dim-1):
            e_iphi[i,i+1] = 1.0 # TODO !!!fa pe foaie sa intelegi de ce operatorul de faza muta starea |n> în |n-1> (sau |n+1>), deci are 1 pe superdiagonală
        e_iphi_dag = e_iphi.conj().T

        cos_phi = (e_iphi + e_iphi_dag) / 2.0 # Euler's identity
        sin_phi = (e_iphi - e_iphi_dag) / 2j

        return n, cos_phi, sin_phi

    def get_FockBasisOperators(self, dim):
        H_charge_basis = self.UncoupledTransmon_Dia().toarray()

        _, V = np.linalg.eigh(H_charge_basis)
        # truncate to Fock basis:
        V_dim = V[:,:dim] # V will have eigenvectors on each column
        H_Fock_basis = V_dim.conj().T @ H_charge_basis @ V_dim

        # a_op = np.zeros((dim,dim), dtype=complex)
        # for n in range (1,dim): # non-zero values only under diagonal
        #     a_op[n-1,n] = np.sqrt(n) # aproximation for H.O.
        # a_dag_op = a_op.conj().T

        n_charge_basis, _, _ = self.get_ChargeBasisOperators()
        n_Fock_basis = V_dim.conj().T @ n_charge_basis @ V_dim # this operator generates transitions between levels

        return H_Fock_basis, n_Fock_basis



class Pulse:
    def __init__(self, tg=None, std_dev=None, amplitude=None):
        self.tg = tg
        self.std_dev = std_dev
        self.amplitude = amplitude

    @property
    def tg(self): return self._tg #._ for actual internal parameter, not setter function; otherwise enters infinite recursion

    @tg.setter
    def tg(self, value): self._tg = value

    @property
    def std_dev(self): return self._std_dev

    @std_dev.setter
    def std_dev(self, value): self._std_dev = value

    @property
    def amplitude(self): return self._amplitude

    @amplitude.setter
    def amplitude(self, value): self._amplitude = value

# ----------------------------------------------------

    def Gaussian(self, t): # Gambetta 2011 eq 3.2 ref [35, 38]
        # t = []
        # if t > self.tg: envelope[t] = 0 but I think the fraction form already does that
        numerator = np.exp( - (t - self.tg * 0.5) ** 2 / (2 * (self.std_dev **2)) ) - np.exp( - self.tg ** 2 / (8 * (self.std_dev ** 2)) )
        denominator = np.sqrt(2 * np.pi * (self.std_dev ** 2)) * erf(self.tg / (np.sqrt(8) * self.std_dev)) - self.tg * np.exp( - self.tg ** 2 / (8 * (self.std_dev ** 2)) ) # erf from scipy.special
        envelope = self.amplitude * (numerator / denominator)
        return envelope

# std_dev = 1/3
# tg = 4 * std_dev
# amplitude = np.pi
# t = np.linspace(0, tg, 1000)
#
# pulse = Pulse(tg, std_dev, amplitude)
# omega_t = pulse.Gaussian(t)
#
# plt.figure(figsize=(9,9))
# plt.plot(t, omega_t)
# plt.show()
#
# def test_function():
#
#     std_dev = 1 / 3
#     tg = 4 * std_dev
#     amplitude = np.pi
#     t = np.linspace(0, tg, 1000)
#     pulse = Pulse(tg, std_dev, amplitude)
#     omega_t = pulse.Gaussian(t)
#
#     assert pulse.Gaussian(0) == 0
#     assert pulse.Gaussian(tg) == 0
#
#     area = simpson(omega_t, t)
#     theta = 2 * np.pi * area
#     assert  np.isclose(area, amplitude) # pulse area theorem
#
#     # TODO: a lot of other asserts needed, after more code is developed
# test_function()



