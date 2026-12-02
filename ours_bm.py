import time
import stim
import numpy as np
import networkx as nx

from qiskit import QuantumCircuit
from qiskit.circuit.library import PermutationGate
from qiskit.transpiler import CouplingMap

from utils import two_qubit_gate_count, qiskit_to_gate_list, reverse_mapping, verify_result, ct_stim_to_qiskit
from mapping_pairs import construct_tree_pairs
from ct_synthesise_pairs import tableau_to_circuit_pairs

def import_ct_from_stim(tableau, num_logical_qubits):
    gadget_data = np.zeros((num_logical_qubits*2, num_logical_qubits), dtype=np.uint8)
    phase_data = np.zeros((num_logical_qubits*2), dtype=np.uint8)
    conversion = {0: 0b00, 1: 0b01, 2: 0b11, 3: 0b10} # Stim tableaus 0=i, 1=x, 2=y, 3=z
    for i in range(num_logical_qubits):
        for j in range(num_logical_qubits):
            gadget_data[i, j] = conversion[tableau.x_output_pauli(i, j)]
            gadget_data[i+num_logical_qubits, j] = conversion[tableau.z_output_pauli(i, j)]
    conversion_phase = {1: 0, -1: 1} 
    for i in range(num_logical_qubits):
        phase_data[i] = conversion_phase[tableau.x_sign(i)]
        phase_data[i+num_logical_qubits] = conversion_phase[tableau.z_sign(i)]
    return gadget_data, phase_data

def coupling_map_to_graph(coupling_map):
    edges = coupling_map.get_edges()
    graph = nx.Graph()
    graph.add_edges_from(edges)
    return graph

def gate_list_to_qiskit(gate_list, num_qubits, permutation=None):
    qc = QuantumCircuit(num_qubits)
    for gate_type, qubits in gate_list:
        if gate_type == 'CX':
            qc.cx(qubits[0], qubits[1])
        elif gate_type == 'Vdg':
            qc.sxdg(qubits[0])
        elif gate_type == 'Sdg':
            qc.sdg(qubits[0])
        elif gate_type == 'H':
            qc.h(qubits[0])
        elif gate_type == 'S':
            qc.s(qubits[0])
        elif gate_type == 'V':
            qc.sx(qubits[0])
        else:
            raise ValueError(f"Unknown gate type {gate_type}")
    if permutation is not None:
         perm_gate = PermutationGate(permutation)
         qc.append(perm_gate, list(range(num_qubits)))
    return qc

rounds = 100
for i in [2,3,4,5,6,7,8,9,10]:
    for j in [0,1]:
        topo = CouplingMap.from_grid(i, i+j)
        nr_qubits = i*(i+j)
        time_sum = 0
        cnot_sum = 0
        cnot_depth_sum = 0
        for k in range(rounds):
            tableau_original = stim.Tableau.random(nr_qubits)
        
            # permution: one must permut resulting circuit to be run in target device
            input_mapping = list(range(nr_qubits))
            output_mapping = list(range(nr_qubits))
            gate_mapping = list(range(nr_qubits))

            tab = tableau_original.inverse()    
            topo_graph = coupling_map_to_graph(topo)
            root_pairs, tree_pairs = construct_tree_pairs(topo_graph, nr_qubits)

            gadget_data, phase_data = import_ct_from_stim(tab, nr_qubits)
            start = time.time()
            circ, output_mapping = tableau_to_circuit_pairs(gadget_data, phase_data, topo_graph, allow_permutation=True)
            running_time = time.time() - start
            time_sum += running_time

            qc = gate_list_to_qiskit(circ, nr_qubits)
            circ = qiskit_to_gate_list(qc)
            cnot, depth = two_qubit_gate_count(qc)
            cnot_sum += cnot
            cnot_depth_sum += depth

            topo_qiskit = CouplingMap.from_grid(i, i+j)
            verify_result(circ, tableau_original, topo_qiskit, input_mapping, output_mapping, gate_mapping)
        print(f"{nr_qubits},{round(cnot_sum/rounds, 1)},{round(cnot_depth_sum/rounds, 1)},{round(time_sum/rounds*1000, 1)}")


