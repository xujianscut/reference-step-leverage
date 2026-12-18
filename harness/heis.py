import os as _os; _ROOT = _os.environ.get('RSL_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
if __name__ == '__main__': _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))
"""Second physical system: Heisenberg model (paper uses Heisenberg + HVA at 20 qubits).
We keep the SAME ansatz family as their released code (HEA) so the only change is the
Hamiltonian -- isolating 'is the finding TFIM-specific?' from 'is it ansatz-specific?'."""
import sys, numpy as np
sys.path.insert(0,f'{_ROOT}/third_party/PALQO')
sys.path.insert(0,f'{_ROOT}/harness')
import quimb.tensor as qtn
from vqa import create_ansatz_circuit, calculate_energy
from counter import OracleCounter
from harness import calls_to_reach, vqe

def make_heis(nq, depth, j=(1.0,1.0,1.0), bz=0.0, seed=2025):
    H = qtn.MPO_ham_heis(nq, j=j, bz=bz)
    circ = create_ansatz_circuit(nq, depth, entangling_gate="CZ")
    tnopt = qtn.TNOptimizer(circ.psi, calculate_energy, loss_constants={"hamiltonian": H},
                            autodiff_backend="jax", optimizer="sgd", tags=["RZ","RY"])
    fn = tnopt.vectorized_value_and_grad; npar = tnopt.vectorizer.d
    fn(np.zeros(npar))
    dmrg = qtn.DMRG2(H, bond_dims=[16,32,64,128]); dmrg.solve(tol=1e-10, verbosity=0)
    np.random.seed(seed)
    return fn, npar, np.random.uniform(0,1,npar), float(dmrg.energy)
