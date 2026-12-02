from typing import Any

import numpy as np
import networkx as nx
import rustworkx as rx
from gates import apply_S, apply_H, apply_V, apply_cnot, apply_I, apply_SV, apply_VS, apply_Sdg, apply_Vdg
from resolve_in_pairs import min_edge_options, GATE_MAP

def tableau_to_circuit_pairs(
        gadget_data: np.ndarray, 
        phase_data: np.ndarray, 
        topo: nx.Graph, 
        allow_permutation: bool=True
        ) -> tuple[list[tuple[str, tuple[int, ...]]], list[int]]:
    num_qubits = gadget_data.shape[1]
    qc_out = []

    # Create algorithm datastructures

    # Array representing removed gadgets. 1 if gadget is removed, 0 otherwise.
    removed_gadgets = np.zeros((num_qubits), dtype=np.uint8) # Array representing removed gadgets
    removed_qubits = np.zeros((num_qubits), dtype=np.uint8) # Array representing removed gadgets

    # Output permutation
    perm_out = [-1 for _ in range(num_qubits)]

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

    general_data = (gadget_data, phase_data, removed_gadgets, removed_qubits)
    circ_data = (qc_out, perm_out)

    # create table graph from device graph and remove non-used qubits
    # qubit_tree = remove_non_used_qubits_from_tree(removed_qubits, tree)
    qubit_graph = topo.copy()
    qubit_rx_graph, rx_node_indices = to_rustworkx_graph(topo)

    # distance measure from the center
    apsp = dict(nx.floyd_warshall(topo))

    # Main loop of the algorithm. We will keep removing gadget pairs until all gadget pairs 
    # are removed and all qubits are mapped.  
    while len(qubit_graph.nodes) > 1:

        # 1) select which pair to remove and which is target qubit for that row
        gadget_pair_scores = dict()
        for x in range(num_qubits):
            if removed_gadgets[x] == 0:
                gadget_pair_scores[x] = gadget_pair_score(
                    general_data,
                    qubit_graph,
                    x,
                    rustworkx_graph=qubit_rx_graph,
                    node_indices=rx_node_indices,
                )
        min_column, min_node_score, min_pair, min_gadget_score = -1, -1, -1, -1
        articulation_nodes = set(nx.articulation_points(qubit_graph))
        for column in range(num_qubits):
            if (column in qubit_graph) and column not in articulation_nodes:
                node_score = 0
                for j in range(num_qubits):
                    if (j in qubit_graph):
                        node_score -= apsp[column][j]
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
#        print(f"Resolving gadget pair {min_gadget_pair} with qubit {min_column} with score {gadget_score}")
        reduce_row(min_pair, min_column, general_data, circ_data, qubit_graph)

        # 3) remove node from qubit_graph and remove gadget-pair from remaining_gadgets
#        print(f"Removing qubit (tree node) {min_column} and gadget pair {min_gadget_pair}")
        qubit_graph.remove_node(min_column)
        qubit_rx_graph.remove_node(rx_node_indices[min_column])
        removed_gadgets[min_pair] = 1
        removed_qubits[min_column] = 1
        # Update permutation
        perm_out[min_column] = min_pair

    # Correct zx in last rows last pair
    gadget = -1
    for g in range(num_qubits):
        if removed_gadgets[g] == 0:
            gadget = g
            break
    last_leg = list(qubit_graph.nodes())[0]
    if gadget_data[gadget, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau(apply_S, last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    elif gadget_data[gadget, last_leg] == 0b10:
        add_gate_to_circuit_and_tableau(apply_H, last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    if gadget_data[gadget+num_qubits, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau(apply_V, last_leg, gadget_data, phase_data, qc_out, removed_gadgets)
    perm_out[last_leg] = gadget
 
    # Undo phase signs
    for q in range(num_qubits):
        if phase_data[q] == 1:
            qubit = -1
            for i in range(num_qubits):
                if gadget_data[q, i] != 0b00:
                    qubit = i
                    break
            add_gate_to_circuit_and_tableau(apply_S, qubit, gadget_data, phase_data, qc_out)
            add_gate_to_circuit_and_tableau(apply_S, qubit, gadget_data, phase_data, qc_out)
        if phase_data[q+num_qubits] == 1:
            qubit = -1
            for i in range(num_qubits):
                if gadget_data[q+num_qubits, i] != 0b00:
                    qubit = i
                    break
            add_gate_to_circuit_and_tableau(apply_V, qubit, gadget_data, phase_data, qc_out)
            add_gate_to_circuit_and_tableau(apply_V, qubit, gadget_data, phase_data, qc_out)
    return qc_out, perm_out

def gadget_pair_score(
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        qubit_graph: nx.Graph, 
        pair: int, 
        target_qubit: int=None,
        rustworkx_graph: rx.PyGraph=None,
        node_indices: dict=None,
        ) -> int:
    gadget_data, _, _, _ = general_data
    num_gadgets, num_qubits = gadget_data.shape
    if rustworkx_graph is None or node_indices is None:
        rustworkx_graph, node_indices = to_rustworkx_graph(qubit_graph)

    G = rustworkx_graph.copy()
    active_indices = set(G.node_indices())
    identity_indices = [
        node_index
        for node, node_index in node_indices.items()
        if node_index in active_indices
        and gadget_data[pair, node] == 0
        and gadget_data[pair + num_qubits, node] == 0
    ]
    nr_I = len(identity_indices)
    target_index = node_indices.get(target_qubit)

    while identity_indices:
        articulation_nodes = set(rx.articulation_points(G))
        for node_index in identity_indices:
            if node_index != target_index and node_index not in articulation_nodes:
                identity_indices.remove(node_index)
                G.remove_node(node_index)
                nr_I -= 1
                break
        else:
            break
    return G.num_nodes() + nr_I

def to_rustworkx_graph(graph: nx.Graph) -> tuple[rx.PyGraph, dict]:
    rustworkx_graph = rx.PyGraph(multigraph=False)
    node_indices = {node: rustworkx_graph.add_node(node) for node in graph}
    rustworkx_graph.add_edges_from_no_data(
        (node_indices[first], node_indices[second])
        for first, second in graph.edges()
    )
    return rustworkx_graph, node_indices

def create_gadget_graph(
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        qubit_graph: nx.Graph, 
        pair: int,
        target_qubit: int=None
        ) -> tuple[nx.Graph, int]:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    num_gadgets, num_qubits = gadget_data.shape
    G = qubit_graph.copy()
    nr_I = 0
    nodes = list(G.nodes())
    for q in nodes:
        if gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] == 0:
            G.nodes[q]['type'] = 'I'
            nr_I += 1
        elif gadget_data[pair, q] != 0 and gadget_data[pair + num_qubits, q] == 0:
            G.nodes[q]['type'] = '>'
        elif gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] != 0:
            G.nodes[q]['type'] = '<'
        elif gadget_data[pair, q] != gadget_data[pair + num_qubits, q]:
            G.nodes[q]['type'] = 'A'
        else:
            G.nodes[q]['type'] = 'C'

    quit = False
    while not quit:
        articulation_nodes = set(nx.articulation_points(G))
        non_cutting = [q for q in G.nodes() if q not in articulation_nodes and q!=target_qubit]
        if len(non_cutting)==0:
            break
        quit = True
        for q in non_cutting:
            if G.nodes[q]['type'] == 'I':
                nr_I -= 1
                quit = False
                G.remove_node(q)
                break
    return G, nr_I

def reduce_row(
        pair: int, 
        target_qubit: int, 
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        circ_data: tuple[list[tuple[str, tuple[int, ...]]], list[int]], 
        qubit_graph: nx.Graph
        ) -> None:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    num_gadgets, num_qubits = gadget_data.shape
    qc_out, perm_out = circ_data

    gadget_graph, nr_I = create_gadget_graph(general_data, qubit_graph, pair, target_qubit)
    while True:
        if len(gadget_graph.nodes()) < 2: # Only target_qubit left, we are done
            break

        # Find a leaf and abstract gate sequences to reduce leaf
        abs_gates, qubit = min_edge_options(gadget_graph, target_qubit)

        for edge, type_old, type_new in abs_gates:
            current_paulis = ((int(gadget_data[pair, edge[0]]), int(gadget_data[pair, edge[1]])), (int(gadget_data[pair+num_qubits, edge[0]]), int(gadget_data[pair+num_qubits, edge[1]])))
            # Find possible circuit gate sequances from abstarcted gate sequences
            gate_options = GATE_MAP[(type_old, type_new, current_paulis)] # Returns (qubits), qubit1 gate, qubit2 gate
            # Check what circuit gate sequence is best in terms of remaining rows
            circ_gates = gate_options[0] # Just take the first option for now
            # Execute best circuit gate sequnce
            add_cnot_and_single_qubit_gates(edge, circ_gates, general_data, circ_data) 
        gadget_graph.remove_node(qubit)
        update_gadget_graph(gadget_graph, general_data, pair)
    # Change last leg to Z/X
    last_leg = -1
    for q in range(num_qubits):
        if gadget_data[pair, q] != 0b00:
            last_leg = q
            break
    if gadget_data[pair, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau(apply_S, last_leg, gadget_data, phase_data, qc_out)
    elif gadget_data[pair, last_leg] == 0b10:
        add_gate_to_circuit_and_tableau(apply_H, last_leg, gadget_data, phase_data, qc_out)
    if gadget_data[pair+num_qubits, last_leg] == 0b11:
        add_gate_to_circuit_and_tableau(apply_V, last_leg, gadget_data, phase_data, qc_out)

def update_gadget_graph(
        gadget_graph: nx.Graph, 
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        pair: int
        ) -> None:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    num_gadgets, num_qubits = gadget_data.shape
    for q in gadget_graph.nodes():
        if gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] == 0:
            gadget_graph.nodes[q]['type'] = 'I'
        elif gadget_data[pair, q] != 0 and gadget_data[pair + num_qubits, q] == 0:
            gadget_graph.nodes[q]['type'] = '>'
        elif gadget_data[pair, q] == 0 and gadget_data[pair + num_qubits, q] != 0:
            gadget_graph.nodes[q]['type'] = '<'
        elif gadget_data[pair, q] != gadget_data[pair + num_qubits, q]:
            gadget_graph.nodes[q]['type'] = 'A'
        else:
            gadget_graph.nodes[q]['type'] = 'C'

def add_single_gate_to_circuit(
        qc_out: list[tuple[str, tuple[int, ...]]], 
        gate: Any, 
        qubit: int
        ) -> None:
    if gate == apply_S:
        qc_out.append(('S', (qubit,)))
    elif gate == apply_V:
        qc_out.append(('V', (qubit,)))
    elif gate == apply_Sdg:
        qc_out.append(('Sdg', (qubit,)))
    elif gate == apply_Vdg:
        qc_out.append(('Vdg', (qubit,)))
    elif gate == apply_H:
        qc_out.append(('H', (qubit,)))
    elif gate == apply_VS:
        qc_out.append(('V', (qubit,)))
        qc_out.append(('S', (qubit,)))
    elif gate == apply_SV:
        qc_out.append(('S', (qubit,)))
        qc_out.append(('V', (qubit,)))
    elif gate == apply_I:
        pass
    else:
        print('ERROR: Unsupported gate in add_cnot_and_single_qubit_gates', gate)
        input()

def add_gate_to_circuit_and_tableau(
        gate: Any, 
        qubit: int, 
        gadget_data: np.ndarray, 
        phase_data: np.ndarray, 
        qc_out: list[tuple[str, tuple[int, ...]]],
        removed_gadgets: np.ndarray=None,
        ) -> None:
    add_single_gate_to_circuit(qc_out, gate, qubit)
    append_single_gate_to_tableau(gate, qubit, gadget_data, phase_data, removed_gadgets)

def append_single_gate_to_tableau(
        gate: Any, 
        qubit: int, 
        gadget_data: np.ndarray, 
        phase_data: np.ndarray,
        removed_gadgets: np.ndarray = None,
        ) -> None:
    if gate == apply_S:
        gate = apply_S
    elif gate == apply_V:
        gate = apply_V
    num_gadgets, num_qubits = gadget_data.shape
    for g in range(num_gadgets):
        if removed_gadgets is not None and removed_gadgets[g % num_qubits] == 1:
            continue
        gadget_data[g, qubit], phase_data[g] = gate(gadget_data[g, qubit], phase_data[g])

def add_cnot_and_single_qubit_gates(
        edge: tuple[int, int], 
        gates: tuple[Any, Any], 
        general_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
        circ_data: tuple[list[tuple[str, tuple[int, ...]]], list[int]]
        ) -> None:
    gadget_data, phase_data, removed_gadgets, removed_qubits = general_data
    qc_out, perm_out = circ_data
    num_gadgets, num_qubits = gadget_data.shape

    gate1,gate2 = gates
    qubit1,qubit2 = edge
    add_single_gate_to_circuit(qc_out, gate1, qubit1)
    add_single_gate_to_circuit(qc_out, gate2, qubit2)
    qc_out.append(('CX', (qubit1, qubit2)))
    # Propagate gates through all remaining gadgets
    g1 = gate1
    if gate1 == apply_S:
        g1 = apply_S
    elif gate1 == apply_V:
        g1 = apply_V
    g2 = gate2
    if gate2 == apply_S:
        g2 = apply_S
    elif gate2 == apply_V:
        g2 = apply_V
    for gadget_index in range(num_gadgets):
        if removed_gadgets[gadget_index % num_qubits] == 1:
            continue
        pauli1, pauli2 = gadget_data[gadget_index, qubit1], gadget_data[gadget_index, qubit2]
        if pauli1 == 0b00 and pauli2 == 0b00:
            continue
        phase = phase_data[gadget_index]
        # Apply possible single qubit gates
        if g1 is not None:
            pauli1, phase = g1(pauli1, phase)
        if g2 is not None:
            pauli2, phase = g2(pauli2, phase)
        # Apply CNOT gate
        pauli1, pauli2, phase = apply_cnot(pauli1, pauli2, phase)
        gadget_data[gadget_index, qubit1], gadget_data[gadget_index, qubit2] = pauli1, pauli2
        phase_data[gadget_index] = phase

def remove_non_used_qubits_from_tree(
        removed_qubits: np.ndarray, 
        tree: nx.Graph,
        ) -> nx.Graph:
    G = tree.copy()
    for q in list(G.nodes()):
        if removed_qubits[q] == 1:
            G.remove_node(q)
    return G

