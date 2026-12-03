import numpy as np
import rustworkx as rx
from gates import PAULI_GATE_LOOKUPS, TRANSPOSE_GATE
from resolve_in_pairs import min_edge_options, GATE_MAP

def tableau_to_circuit_pairs(
        gadget_data: np.ndarray, 
        phase_data: np.ndarray, 
        topo: rx.PyGraph, 
        allow_permutation: bool=True
        ) -> tuple[list[tuple[str, tuple[int, ...]]], list[int]]:
    num_qubits = gadget_data.shape[1]
    qc_out: list[tuple[str, tuple[int, ...]]] = []

    # Create algorithm datastructures

    # Array representing removed gadgets. 1 if gadget is removed, 0 otherwise.
    removed_gadgets = np.zeros((num_qubits), dtype=np.uint8) # Array representing removed gadgets
    removed_qubits = np.zeros((num_qubits), dtype=np.uint8) # Array representing removed gadgets

    # Output permutation
    perm_out = [-1 for _ in range(num_qubits)]

    # create table graph from device graph
    qubit_graph = topo.copy()

    # Remove non-used qubits
    for g in range(num_qubits):
        remove_qubit = True
        for q in range(num_qubits):
            if g == q:
                if gadget_data[g, q] != 0b01 or gadget_data[g+num_qubits, q] != 0b10:
                    remove_qubit = False
                    break                
            else:
                if gadget_data[g, q] != 0b00 or gadget_data[g+num_qubits, q] != 0b00:
                    remove_qubit = False
                    break
        if remove_qubit:
            removed_gadgets[g] = 1
            removed_qubits[g] = 1
            perm_out[g] = g
            qubit_graph.remove_node(g)

    qubit_nodes = list(qubit_graph.node_indices())
    qubit_node_set = set(qubit_nodes)
    general_data = (gadget_data, phase_data, removed_gadgets, removed_qubits)
    circ_data = (qc_out, perm_out)

    # distance measure from the center
    apsp = dict(rx.floyd_warshall(qubit_graph))

    # Main loop of the algorithm. We will keep removing gadget pairs until all gadget pairs 
    # are removed and all qubits are mapped.  
    while len(qubit_nodes) > 1:

        # 1) select which pair to remove and which is target qubit for that row
        gadget_pair_scores = dict()
        for q in range(num_qubits):
            if removed_gadgets[q] == 0:
                gadget_pair_scores[q] = gadget_pair_score(general_data, q, qubit_graph, qubit_nodes)
        min_column, min_node_score, min_pair, min_gadget_score = -1, -1, -1, -1
        articulation_nodes = set(rx.articulation_points(qubit_graph))
        for column in range(num_qubits):
            if column in qubit_node_set and column not in articulation_nodes:
                node_score = 0
                for j in qubit_nodes:
                    node_score -= int(apsp[column][j])
                if not allow_permutation:
                    if min_node_score == -1 or min_node_score > node_score or (min_node_score == node_score and min_gadget_score > gadget_pair_scores[column]):
                        min_column = column
                        min_node_score = node_score
                        min_gadget_score = gadget_pair_scores[column]
                        min_pair = column
                    continue
                for pair in range(num_qubits):
                    if removed_gadgets[pair] == 0:
                        if gadget_data[pair, column] != 0b00 or gadget_data[pair+num_qubits, column] != 0b00:
                            gadget_score = gadget_pair_scores[pair]
                            if min_column == -1 or gadget_score < min_gadget_score or (gadget_score == min_gadget_score and node_score < min_node_score):
                                min_column = column
                                min_node_score = node_score
                                min_gadget_score = gadget_score
                                min_pair = pair

        # 2) Resolve gadget pair
        reduce_row(min_pair, min_column, general_data, circ_data, qubit_graph)

        # 3) remove node from qubit_graph and remove gadget-pair from remaining_gadgets
        qubit_graph.remove_node(min_column)
        qubit_nodes.remove(min_column)
        qubit_node_set.remove(min_column)
        removed_gadgets[min_pair] = 1
        removed_qubits[min_column] = 1
        # Update permutation
        perm_out[min_pair] = min_column

    # Correct zx in last rows last pair
    gadget = -1
    for g in range(num_qubits):
        if removed_gadgets[g] == 0:
            gadget = g
            break
    last_leg = qubit_nodes[0]
    if gadget_data[gadget, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau("S", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    elif gadget_data[gadget, last_leg] == 0b10:
        add_gate_to_circuit_and_tableau("H", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    if gadget_data[gadget+num_qubits, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau("V", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    perm_out[gadget] = last_leg
 
    # Undo phase signs
    for q in range(num_qubits):
        if phase_data[q] == 1:
            qubit = -1
            for i in range(num_qubits):
                if gadget_data[q, i] != 0b00:
                    qubit = i
                    break
            add_gate_to_circuit_and_tableau("S", qubit, gadget_data, phase_data, qc_out, removed_gadgets)
            add_gate_to_circuit_and_tableau("S", qubit, gadget_data, phase_data, qc_out, removed_gadgets)
        if phase_data[q+num_qubits] == 1:
            qubit = -1
            for i in range(num_qubits):
                if gadget_data[q+num_qubits, i] != 0b00:
                    qubit = i
                    break
            add_gate_to_circuit_and_tableau("V", qubit, gadget_data, phase_data, qc_out, removed_gadgets)
            add_gate_to_circuit_and_tableau("V", qubit, gadget_data, phase_data, qc_out, removed_gadgets)
    qc_out.reverse() # First gate put on the list should be last
    return qc_out, perm_out

def gadget_pair_score(
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        pair: int, 
        qubit_graph: rx.PyGraph,
        qubit_nodes: list[int] | None = None,
        ) -> int:
    G, nr_I = create_gadget_graph(general_data, qubit_graph, pair, qubit_nodes=qubit_nodes)
    return G.num_nodes() + nr_I

def create_gadget_graph(
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        qubit_graph: rx.PyGraph, 
        pair: int,
        target_qubit: int | None = None,
        qubit_nodes: list[int] | None = None,
        ) -> tuple[rx.PyGraph, int]:
    gadget_data, _, _, _ = general_data
    G = qubit_graph.copy()
    _, num_qubits = gadget_data.shape
    identity_nodes = [
        q for q in (G.node_indices() if qubit_nodes is None else qubit_nodes)
        if gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] == 0
    ]
    nr_I = len(identity_nodes)
    while identity_nodes:
        articulation_nodes = set(rx.articulation_points(G))
        for q in identity_nodes:
            if q != target_qubit and q not in articulation_nodes:
                identity_nodes.remove(q)
                nr_I -= 1
                G.remove_node(q)
                break
        else:
            break
    return G, nr_I

def reduce_row(
        pair: int, 
        target_qubit: int, 
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        circ_data: tuple[list[tuple[str, tuple[int, ...]]], list[int]], 
        qubit_graph: rx.PyGraph
        ) -> None:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    _, num_qubits = gadget_data.shape
    qc_out, perm_out = circ_data

    gadget_graph, nr_I = create_gadget_graph(general_data, qubit_graph, pair, target_qubit)
    while True:
        if len(gadget_graph.nodes()) < 2: # Only target_qubit left, we are done
            break

        # Find a leaf and abstract gate sequences to reduce leaf
        node_types, _ = get_node_types(gadget_graph, gadget_data, pair)
        abs_gates, qubit = min_edge_options(gadget_graph, node_types, target_qubit)
        for edge, type_old, type_new in abs_gates:
            current_paulis = ((int(gadget_data[pair, edge[0]]), int(gadget_data[pair, edge[1]])), (int(gadget_data[pair+num_qubits, edge[0]]), int(gadget_data[pair+num_qubits, edge[1]])))
            # Find possible circuit gate sequances from abstarcted gate sequences
            gate_options = GATE_MAP[(type_old, type_new, current_paulis)] # Returns (qubits), qubit1 gate, qubit2 gate
            # Check what circuit gate sequence is best in terms of remaining rows
            circ_gates = gate_options[0] # Just take the first option for now
            # Execute best circuit gate sequnce
            add_cnot_and_single_qubit_gates(edge, circ_gates, general_data, circ_data) 
        gadget_graph.remove_node(qubit)
    # Change last leg to Z/X
    last_leg = -1
    for q in range(num_qubits):
        if gadget_data[pair, q] != 0b00:
            last_leg = q
            break
    if gadget_data[pair, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau("S", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    elif gadget_data[pair, last_leg] == 0b10:
        add_gate_to_circuit_and_tableau("H", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    if gadget_data[pair+num_qubits, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau("V", last_leg, gadget_data, phase_data, qc_out, removed_gadgets)

def get_node_types(
        gadget_graph: rx.PyGraph, 
        gadget_data: np.ndarray, 
        pair: int
        ) -> tuple[dict[int, str],int]:
    num_gadgets, num_qubits = gadget_data.shape
    node_types = {}
    nrI = 0
    for q in gadget_graph.node_indices():
        if gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] == 0:
            node_types[q] = 'I'
            nrI += 1
        elif gadget_data[pair, q] != 0 and gadget_data[pair + num_qubits, q] == 0:
            node_types[q] = '>'
        elif gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] != 0:
            node_types[q] = '<'
        elif gadget_data[pair, q] != gadget_data[pair + num_qubits, q]:
            node_types[q] = 'A'
        else:
            node_types[q] = 'C'
    return node_types, nrI

def add_single_gate_to_circuit(
        qc_out: list[tuple[str, tuple[int, ...]]], 
        gate: str, 
        qubit: int
        ) -> None:
    if  gate == "I":
        pass
    else:
        qc_out.append((gate, (qubit, )))

def add_gate_to_circuit_and_tableau(
        gate: str, 
        qubit: int, 
        gadget_data: np.ndarray, 
        phase_data: np.ndarray, 
        qc_out: list[tuple[str, tuple[int, ...]]],
        removed_gadgets: np.ndarray,
        ) -> None:
    add_single_gate_to_circuit(qc_out, gate, qubit)
    append_single_gate_to_tableau(gate, qubit, gadget_data, phase_data, removed_gadgets)

def append_single_gate_to_tableau(
        gate: str, 
        qubit: int, 
        gadget_data: np.ndarray, 
        phase_data: np.ndarray,
        removed_gadgets: np.ndarray,
        ) -> None:
    gate = TRANSPOSE_GATE[gate]
    num_gadgets, num_qubits = gadget_data.shape
    active_rows = np.arange(num_gadgets)
    active_rows = active_rows[removed_gadgets[active_rows % num_qubits] != 1]
    pauli_lookup, phase_lookup = PAULI_GATE_LOOKUPS[gate]
    paulis = gadget_data[active_rows, qubit]
    gadget_data[active_rows, qubit] = pauli_lookup[paulis]
    phase_data[active_rows] ^= phase_lookup[paulis]

def add_cnot_and_single_qubit_gates(
        edge: tuple[int, int], 
        gates: tuple[str, str], 
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        circ_data: tuple[list[tuple[str, tuple[int, ...]]], list[int]]
        ) -> None:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    qc_out, perm_out = circ_data
    _, num_qubits = gadget_data.shape

    gate1,gate2 = gates
    qubit1,qubit2 = edge
    add_single_gate_to_circuit(qc_out, gate1, qubit1)
    add_single_gate_to_circuit(qc_out, gate2, qubit2)
    qc_out.append(('CX', (qubit1, qubit2)))
    # append gates to tabeau
    g1 = TRANSPOSE_GATE[gate1]
    g2 = TRANSPOSE_GATE[gate2]
    active_qubits = np.flatnonzero(removed_gadgets == 0)
    active_rows = np.concatenate((active_qubits, active_qubits + num_qubits))
    pauli1 = gadget_data[active_rows, qubit1]
    pauli2 = gadget_data[active_rows, qubit2]
    non_identity = (pauli1 != 0) | (pauli2 != 0)
    active_rows = active_rows[non_identity]
    pauli1 = pauli1[non_identity]
    pauli2 = pauli2[non_identity]
    phase = phase_data[active_rows].copy()

    pauli_lookup, phase_lookup = PAULI_GATE_LOOKUPS[g1]
    phase ^= phase_lookup[pauli1]
    pauli1 = pauli_lookup[pauli1]

    pauli_lookup, phase_lookup = PAULI_GATE_LOOKUPS[g2]
    phase ^= phase_lookup[pauli2]
    pauli2 = pauli_lookup[pauli2]

    phase ^= ((pauli1 == 0b01) & (pauli2 == 0b10)) | ((pauli1 == 0b11) & (pauli2 == 0b11))
    pauli1_new = (pauli1 & 0b01) | ((pauli1 ^ pauli2) & 0b10)
    pauli2_new = ((pauli1 ^ pauli2) & 0b01) | (pauli2 & 0b10)
    gadget_data[active_rows, qubit1] = pauli1_new
    gadget_data[active_rows, qubit2] = pauli2_new
    phase_data[active_rows] = phase

