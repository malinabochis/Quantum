import numpy as np
from matplotlib import pyplot as plt
from numpy import real
from scipy.linalg import expm
from scipy.signal import envelope

from DRAG.domain.entities import Transmon, TransmonHamiltonian, Pulse


def get_fidelity(dim):
    # two states
    null = np.zeros(dim, dtype=complex).reshape(dim,1)

    zero = null
    zero[0] = 1

    one = null
    one[1] = 1

    # Pauli matrix eigenvectors as the 6 pure states on the Bloch sphere -> if gate valid for these 6, valid for all states: Bowdrey 2002
    z_plus = zero
    z_minus = one
    x_plus = ( 1/np.sqrt(2) * (zero + one) )
    x_minus = ( 1/np.sqrt(2) * (zero - one) )
    y_plus = ( 1/np.sqrt(2) * (zero + 1j * one) )
    y_minus = ( 1 / np.sqrt(2) * (zero - 1j * one))

    states = [z_plus, z_minus, x_plus, x_minus, y_plus, y_minus]

# qubit:
freq01 = 500.0 #GHz
anh = - 0.2 #200 MHz
qubit = Transmon(freq01 = freq01, anh = anh, ng=0.01)
H_Fock, n_charge_Fock = TransmonHamiltonian(qubit,15).get_FockBasisOperators(5) # dim


#std_dev = 1/3 #ns
std_dev = 1 / 3 / np.abs(anh)
tg = 4 * std_dev #ns
amplitude = np.pi # for X gate
freq_drive = freq01 # in resonance with qubit
#t = np.linspace(0, tg, 1000)
pulse = Pulse(tg, std_dev, amplitude)

drive_op = n_charge_Fock # pt fluxonium este phi_op -> coupling operator

def H_dynamic_at_t(H_Fock_basis, t, pulse, freq_drive, drive_op):
    """
    Calculates system + drive Hamiltonian in the energy basis of unperturbed system at moment t in time
    :param H_Fock_basis:
    :param t:
    :param pulse:
    :param freq_drive:
    :param drive_op:
    :return:
    """
    dim = H_Fock_basis.shape[0]
    n_exc = np.diag(np.arange(dim))
    H_drift_RWA = H_Fock_basis - 2.0 * np.pi * freq_drive * n_exc

    if t > pulse.tg: envelope_value = 0.0
    else: envelope_value = pulse.Gaussian(t) #TODO: make this function generic for any pulse shape

    H_drive = 0.5 * envelope_value * drive_op #TODO: verifica ca op de drive la general, pt transmon de ex, este anvelopa * n in loc de * a+adag
    return H_drift_RWA + H_drive

assert np.allclose(H_dynamic_at_t(H_Fock, 2*tg, pulse, freq_drive, n_charge_Fock), H_dynamic_at_t(H_Fock, 0, pulse, freq_drive, n_charge_Fock))


def get_pure_state_evolution(psi, H_0_Fock, pulse, freq_drive, drive_op, t_steps=500): # first level is called 0
    """
    Calculates |Psi0(t)> and retain the values of Psi0 at each time t in an array
    :param H_0_Fock:
    :param pulse:
    :param freq_drive:
    :param drive_op:
    :param t_steps:
    :return:
    """
    dim = H_0_Fock.shape[0]
    psi = psi[:dim] # makes sure psi and H have the same dimension
    psi = np.asarray(psi, dtype=complex)
    psi_evolution = []
    dt = pulse.tg / t_steps
    t = 0
    while t <= int(pulse.tg + 1): # will run for a bit more than time of gate
        t_mid = t + dt / 2
        H_k = H_dynamic_at_t(H_0_Fock, t_mid, pulse, freq_drive, drive_op)
        U_k = expm(-1j * H_k * dt) # at each step, evolution is calculated for dt time (unitarity is maintained only for dt time)
        psi = U_k @ psi
        psi_evolution.append(psi.copy())
        t += dt
    return psi_evolution

psi0 = [1,0,0,0,0,0]
psi0_evolution = get_pure_state_evolution(psi0, H_Fock, pulse, freq_drive, drive_op, 1000)
# population0 = [np.abs(pop_t[0])**2 for pop_t in psi0_evolution]
population = np.abs(psi0_evolution) ** 2
pop0 = []
t = 0
for _ in population:
    pop0.append(population[t][0])
    t += 1
#
# psi1 = [0,1,0,0,0,0]
# psi1_evolution = get_pure_state_evolution(psi1, H_Fock, pulse, freq_drive, drive_op, 1000)
# pop = np.abs(psi1_evolution) ** 2
# pop1 = []
# t = 0
# for _ in pop:
#     pop1.append(pop[t][0])
#     t += 1

# state1 = evolution_pure_Fockstate_from_ground(H_Fock, pulse, freq_drive, drive_op, 500)
# state2 = evolution_pure_Fockstate_from_ground(H_Fock, pulse, freq_drive, drive_op, 500)

psi2 = [0,0,1,0,0,0]
psi2_evolution = get_pure_state_evolution(psi2, H_Fock, pulse, freq_drive, drive_op, 1000)
pop = np.abs(psi2_evolution) ** 2
pop2 = []
t = 0
for _ in pop:
    pop2.append(pop[t][0])
    t += 1

t = np.linspace(0, tg, len(population))
plt.plot(t, pop2, label="Population |2>")
# plt.plot(t, pop1, label="Population |1>")
# plt.plot(t, state2, label="Populație |2>")
plt.xlabel("t (ns)")
plt.ylabel("population")
plt.legend()
plt.show()




















# rho used for unpure states...
# def evolution_pure_Fockstate_oflevel(level, H_0_Fock, pulse, freq_drive, drive_op, t_steps=500): # first level is called 0
#     dim = H_0_Fock.shape[0]
#     psi0 = [0.0] * dim
#     # psi0[level] = 1.0
#     psi0[0] = 1.0
#     psi0 = np.asarray(psi0, dtype=complex)
#     rho_k = np.outer(psi0, psi0.conj().T)
#     population = []
#     population.append(np.diag(np.real(rho_k)))
#     population_of_level = []
#     dt = pulse.tg / t_steps
#     t = dt
#     i = 0
#     while t <= pulse.tg:
#         H_k = H_dynamic_at_t(H_0_Fock, t, pulse, freq_drive, drive_op)
#         U_k = expm(-1j * H_k * dt) # this should instead be master excuation solution
#         rho_k = U_k @ rho_k @ U_k.conj().T
#         population.append(np.diag(np.real(rho_k))) # list of each level population for each time step
#         population_of_level.append(population[i][level])
#         i += 1
#         t += dt
#     return population_of_level
#
# state0 = evolution_pure_Fockstate_oflevel(0, H_Fock, pulse, freq_drive, drive_op, 500)
# state1 = evolution_pure_Fockstate_oflevel(1, H_Fock, pulse, freq_drive, drive_op, 500)
# state2 = evolution_pure_Fockstate_oflevel(2, H_Fock, pulse, freq_drive, drive_op, 500)
#
# t = np.linspace(0, tg, 500)
# plt.plot(t, state0, label="Populație |0>")
# plt.plot(t, state1, label="Populație |1>")
# plt.plot(t, state2, label="Populație |2>")
# plt.xlabel("t (ns)")
# plt.ylabel("population")
# plt.legend()
# plt.show()





#
# # 7. Evoluția (fără decoerență pentru început - ecuația Schrödinger)
# def pure_state_evolution(psi_0, omega_drive, t_span, t_step = 500):
#     rho_0 = psi_0 @ psi_0.conj().T
#     sum = 0.0
#     sim_step = np.linspace(0.0, t_span, t_step)
#     state_evolution = []
#     for k in sim_step:
#         E_k, V_k = np.linalg.eigh(H_RWA(k,omega_drive))
#         E_k_dag = E_k.conj().T
#         rho_k = E_k @ rho_0 @ E_k_dag
#         sum += rho_k
#         state_evolution[k] = sum
#     #return state_evolution
#
#     dt = t_span / t_step
#     rho = np.array([[1, 0], [0, 0]], dtype=complex)  # initialization
#
#     # RWA: H_rwa = H_drive
#     H0_rwa = np.zeros((3, 3), dtype=complex)
#     for i in range(nr_steps):
#         # Amplitudinea reală este amps[i] * max_amp
#         H_drive = (amps[i] * max_amp) * target_op  # Hamiltonian for gates that need only one control parameter (X, Z gates)
#         H = H0_rwa + H_drive
#         U_step = expm(-1j * H * dt)  # time evolution operator
#
#         # unitary evolution:
#         rho = U_step @ rho @ U_step.conj().T



#
#
# # 8. Testarea evoluției pentru o stare
# t_span = (0, tg * 1.2) # Simulăm până după terminarea pulsului
# rho_final = simulate_state(x_plus, t_span)
#
# # Populația finală pe nivelurile leakage
# leakage_prob = np.trace(rho_final[2:, 2:]).real
# print(f"Leakage prob (nivel 2+): {leakage_prob:.2e}")
#
#



