import numpy as np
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
anh = -0.2 #200 MHz
qubit = Transmon(freq01 = freq01, anh = anh, ng=0.01)
H, n = TransmonHamiltonian(qubit,15).get_FockBasisOperators(3) # TODO: afla daca n in baza fock este asta sau e doar diag(1 2 3 4)


std_dev = 1/3 #ns
tg = 4 * std_dev #ns
amplitude = np.pi # for X gate
freq_drive = freq01 # in resonance with qubit
t = np.linspace(0, tg, 1000)
pulse = Pulse(tg, std_dev, amplitude)

drive_op = n # pt fluxonium este phi_op -> coupling operator

def H_dynamic_at_t(H_Fock_basis, t, pulse, freq_drive, drive_op):
    dim = H_Fock_basis.shape[0]
    n_exc = np.diag(np.arange(dim))
    H_drift_RWA = H_Fock_basis - freq_drive * n_exc

    if t > pulse.tg: envelope_value = 0.0
    else: envelope_value = pulse.Gaussian(t)

    H_drive = 0.5 * envelope_value * drive_op #TODO: verifica ca op de drive la general, pt transmon de ex, este anvelopa * n in loc de * a+adag
    return H_drift_RWA + H_drive

print(H_dynamic_at_t(H, tg/2, pulse, freq_drive, n))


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
#     H0_rwa = np.zeros((2, 2), dtype=complex)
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



