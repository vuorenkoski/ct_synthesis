from typing import Any

import rustworkx as rx
import networkx as nx
from gates import apply_S, apply_H, apply_V, apply_Sdg, apply_cnot, apply_I, apply_Vdg


def state_graph() -> nx.Graph:
    edges = [('CI','CC'), ('IC','CC'), ('<I','<<'), ('>I','>>'), ('I<','<<'), ('I>','>>'), 

             ('C<','AA'), ('C>','AA'), ('>C','AA'), ('<C','AA'), ('<>','AA'), ('><','AA'), 
             ('C<','C>'), ('C<','><'), ('C>','<>'), ('<C','>C'), ('<C','<>'), ('>C','><'), 

             ('AI','AC'), ('IA','CA'), 
             ('A<','AC'), ('<A','AC'), ('A<','CA'), ('<A','CA'), ('A<','AI'), ('<A','IA'), 
             ('A>','AC'), ('>A','AC'), ('A>','CA'), ('>A','CA'), ('A>','AI'), ('>A','IA'), 

             ('A>','A<'), ('A<','A>'), ('<A','>A'), ('>A','<A'),
             ('A>','<A'), ('A<','>A')
             ]
    G = nx.Graph()
    G.add_edges_from(edges)
    return G
STATE_GRAPH = state_graph()

GATES1: list[tuple[Any, str]] = [(apply_I, 'I'), (apply_H, 'H'), (apply_V, 'V')]
GATES2: list[tuple[Any, str]] = [(apply_H, 'S'), (apply_S, 'H'), (apply_V, 'V')]

def gate_map() -> tuple[dict, dict]:
    ret = dict()
    ret2 = dict()
    pauli1_ops = [0b01, 0b10, 0b11, 0b00]
    pauli2_ops = []
    for op1 in pauli1_ops:
        for op2 in pauli1_ops:
            pauli2_ops.append((op1, op2))
    pauli4_ops = []
    for op1 in pauli2_ops:
        for op2 in pauli2_ops:
            pauli4_ops.append((op1, op2))
    pauli4_ops.remove(((0b00, 0b00), (0b00, 0b00)))
    for ops in pauli4_ops:
        state_old = [' ', ' ']
        for i in range(2):
            if ops[0][i] == 0b00 and ops[1][i] == 0b00:
                state_old[i] = 'I'
            elif ops[0][i] != 0b00 and ops[1][i] == 0b00:
                state_old[i] = '>'
            elif ops[0][i] == 0b00 and ops[1][i] != 0b00:
                state_old[i] = '<'
            elif ops[0][i] == ops[1][i]:
                state_old[i] = 'C'
            else:
                state_old[i] = 'A'
        for gate1,gname1 in GATES1:
            for gate2,gname2 in GATES2:
                ops_new = [[None, None], [None, None]]
                for i in range(2):
                    ops_new[i][0], _ = gate1(ops[i][0], 0)
                    ops_new[i][1], _ = gate2(ops[i][1], 0)
                    ops_new[i][0], ops_new[i][1],_ = apply_cnot(ops_new[i][0], ops_new[i][1], 0)
                state_new = [' ', ' ']
                for i in range(2):
                    if ops_new[0][i] == 0b00 and ops_new[1][i] == 0b00:
                        state_new[i] = 'I'
                    elif ops_new[0][i] != 0b00 and ops_new[1][i] == 0b00:
                        state_new[i] = '>'
                    elif ops_new[0][i] == 0b00 and ops_new[1][i] != 0b00:
                        state_new[i] = '<'
                    elif ops_new[0][i] == ops_new[1][i]:
                        state_new[i] = 'C'
                    else:
                        state_new[i] = 'A'
                if state_old != state_new:
                    if (state_old[0]+state_old[1], state_new[0]+state_new[1], ops) not in ret:
                        ret[(state_old[0]+state_old[1], state_new[0]+state_new[1], ops)] = [(gate1, gate2)]
                        ret2[(state_old[0]+state_old[1], state_new[0]+state_new[1], ops)] = [(gname1, gname2)]
                    else:
                        ret[(state_old[0]+state_old[1], state_new[0]+state_new[1], ops)].append((gate1, gate2))
                        ret2[(state_old[0]+state_old[1], state_new[0]+state_new[1], ops)].append((gname1, gname2))

    # check that each edge in state graph is in dict
    edges = [(u, v) for u, v in STATE_GRAPH.edges()] + [(v, u) for u, v in STATE_GRAPH.edges()]
    for edge in edges:
        found = False
        for key in ret:
            if key[0] == edge[0] and key[1] == edge[1]:
                found = True
                break
        if not found:
            print('ERROR, edge not found in gate map', edge)
            input()

    # check that each edge in dict is in state graph
    for key in ret:
        if key[0] not in STATE_GRAPH.nodes() or key[1] not in STATE_GRAPH.nodes():
            print('ERROR, node not found in state graph', key)
            input()
        if not STATE_GRAPH.has_edge(key[0], key[1]):
            print('ERROR, edge not found in state graph', key)
            input()
    return ret, ret2

GATE_MAP, GATE_MAP_NAMES = gate_map()

def check_gate_map() -> None:
    for gate11 in GATES1:
        for gate12 in GATES2:
            for gate21 in GATES1:
                for gate22 in GATES2:
                    if (gate11, gate12) == (gate21, gate22):
                        continue
                    duplicate = True
                    for k, v in GATE_MAP.items():
                        if ((gate11, gate12) in v) != ((gate21, gate22) in v):
                            duplicate = False
                            break
                    if duplicate:
                        print('ERROR, duplicate gates found', (gate11, gate12), (gate21, gate22))

def get_edge_type(
        tree: nx.Graph, 
        edge: tuple[int, int]
        ) -> str:
    node1, node2 = edge
    type1 = tree.nodes[node1]['type']
    type2 = tree.nodes[node2]['type']
    return type1+type2

def resolve_2qubits(
        qubits: tuple[int, int], 
        node_types: dict[int, str]
        ) -> tuple[list[tuple[tuple[int, int], str, str]], int, str]:
    edge1 = (qubits[0],qubits[1])
    type1 = (node_types[edge1[0]] + node_types[edge1[1]])
    all_gates = []
    priority = -1
    if type1 in ['CC', '>>', '<<', 'CA', '<A', '>A']: # --> I*.   Ei muutosta
        all_gates.append((edge1, type1, 'I'+type1[1]))
        priority = 0
    elif type1 in ['A>', 'A<']: # --> IA                          Ei muutosta 
        all_gates.append((edge1, type1, 'CA'))
        all_gates.append((edge1, 'CA', 'IA'))
        priority = 1
    elif type1 in ['AC']: # --> IA                                C --> A
        all_gates.append((edge1, type1, '>A'))
        all_gates.append((edge1, '>A', 'IA'))
        priority = 2
    elif type1 in ['CI']: # --> IC                                I --> C
        all_gates.append((edge1, type1, 'CC'))
        all_gates.append((edge1, 'CC', 'IC'))
        priority = 2
    elif type1 in ['>I', '<I']: # --> I<                          I --> <
        all_gates.append((edge1, type1, type1[0]+type1[0]))
        all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
        priority = 2
    elif type1 in ['AI']: # --> IA                                I --> A
        all_gates.append((edge1, type1, 'AC'))
        all_gates.append((edge1, 'AC', '<A'))
        all_gates.append((edge1, '<A', 'IA'))
        priority = 3
    return all_gates, priority, type1

def resolve_3qubits(
        qubits: tuple[int, int, int], 
        node_types: dict[int, str]
        ) -> tuple[list[tuple[tuple[int, int], str, str]], int, str]:
    edge1 = (qubits[0],qubits[1])
    edge2 = (qubits[1],qubits[2])
    type1 = (node_types[edge1[0]] + node_types[edge1[1]])
    type2 = (node_types[edge2[0]] + node_types[edge2[1]])
    all_gates = []
    priority = -1
    if type1 == 'AA':
        if type2 in ['AA']: # AAA -> ICA, better than IA>
            all_gates.append((edge1, 'AA', 'C<'))
            all_gates.append((edge2, '<A', 'CA'))
            all_gates.append((edge1, 'CC', 'IC'))
            priority = 3
        elif False and type2 in ['AA']: # AAA -> IA>, could be also IA<, ICA, I<A, I>A
            all_gates.append((edge2, 'AA', '<>'))
            all_gates.append((edge1, 'A<', 'CA'))
            all_gates.append((edge1, 'CA', 'IA'))
            priority = 3
        elif type2 in ['A>']: # AA> -> I<>, Ei suurta eroa IAA tulokseen
            all_gates.append((edge1, 'AA', '<C'))
            all_gates.append((edge2, 'C>', '<>'))
            all_gates.append((edge1, '<<', 'I<'))
            priority = 3
        elif type2 in ['A<']: # AA> -> I<X
            all_gates.append((edge1, 'AA', '>C'))
            all_gates.append((edge2, 'C<', '><'))
            all_gates.append((edge1, '>>', 'I>'))
            priority = 3
        elif False and type2 in ['A>', 'A<']: # AA> -> IAA, ei eroa edelliseen
            all_gates.append((edge2, type2, 'CA'))
            all_gates.append((edge1, 'AC', '<A'))
            all_gates.append((edge1, '<A', 'IA'))
            priority = 3
        elif type2 in ['AC']: # AAC -> IAA
            all_gates.append((edge2, 'AC', '>A'))
            all_gates.append((edge1, 'A>', 'CA'))
            all_gates.append((edge1, 'CA', 'IA'))
            priority = 3
        elif type2 in ['AI']: # AAI -> IAA
            all_gates.append((edge2, 'AI', 'AC'))
            all_gates.append((edge2, 'AC', '>A'))
            all_gates.append((edge1, 'A>', 'CA'))
            all_gates.append((edge1, 'CA', 'IA'))
            priority = 4
    elif type1 in ['<>', '><']:
        if type2 in ['<A', '>A']: # <>A -> IAC
            all_gates.append((edge2, type2, 'AC'))
            all_gates.append((edge1, type1[0]+'A', 'IA'))
            priority = 2
        elif type2 in ['<>', '><', '<C', '>C']: # <>C -> IAA
            all_gates.append((edge2, type2, 'AA'))
            all_gates.append((edge1, type1[0]+'A', 'IA'))
            priority = 2
        elif type2 in ['<I', '>I']: #  <>I -> I<>
            all_gates.append((edge2, type2, type2[0]+type2[0]))
            all_gates.append((edge2, type2[0]+type2[0], 'I'+type2[0]))
            all_gates.append((edge1, type1[0]+'I', type1[0]+type1[0]))
            all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
            priority = 4
        elif type2 in ['<<', '>>']: # <>> -> I<>
            all_gates.append((edge2, type2, 'I'+type2[1]))
            all_gates.append((edge1, type1[0]+'I', type1[0]+type1[0]))
            all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
            priority = 3
    elif type1 in ['C<', 'C>']:
        if type2 in ['<A', '>A']: # C<A -> IAC
            all_gates.append((edge2, type2, 'AC'))
            all_gates.append((edge1, 'CA', 'IA'))
            priority = 2
        elif type2 in ['<C', '>C', '<>', '><']: # C<C -> IAA
            all_gates.append((edge2, type2, 'AA'))
            all_gates.append((edge1, 'CA', 'IA'))
            priority = 2
        elif type2 in ['<I', '>I']: # C<I -> IC<
            all_gates.append((edge2, type2, type2[0]+type2[0]))
            all_gates.append((edge2, type2[0]+type2[0], 'I'+type2[0]))
            all_gates.append((edge1, 'CI', 'CC'))
            all_gates.append((edge1, 'CC', 'IC'))
            priority = 4
        elif type2 in ['<<', '>>']: # C<< -> IC<
            all_gates.append((edge2, type2, 'I'+type2[1]))
            all_gates.append((edge1, 'CI', 'CC'))
            all_gates.append((edge1, 'CC', 'IC'))
            priority = 3
    elif type1 in ['<C', '>C']:
        if type2 in ['C<', 'C>']: # <C< -> IAA
            all_gates.append((edge2, type2, 'AA'))
            all_gates.append((edge1, type1[0]+'A', 'IA'))
            priority = 2
        elif type2 in ['CA']: # <CA -> I<A
            all_gates.append((edge2, type2, type1[0]+'A'))
            all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
            priority = 2
        elif type2 in ['CC']: # <CC -> I<C
            all_gates.append((edge2, type2, 'IC'))
            all_gates.append((edge1, type1[0]+'I', type1[0]+type1[0]))
            all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
            priority = 3
        elif type2 in ['CI']: # <CI -> I<C
            all_gates.append((edge2, type2, 'CC'))
            all_gates.append((edge2, 'CC', 'IC'))
            all_gates.append((edge1, type1[0]+'I', type1[0]+type1[0]))
            all_gates.append((edge1, type1[0]+type1[0], 'I'+type1[0]))
            priority = 4
    return all_gates, priority, type1 + type2[1]

def min_edge_options(
        graph: rx.PyGraph, 
        node_types: dict[int, str],
        target_qubit: int
        ) -> list[list[tuple[tuple[int, int], str, str]]]:
    # qubits1 = [node for node in tree.nodes() if tree.degree(node) == 1 and node != target_qubit]
    cut = set(rx.articulation_points(graph))
    min_gates = []
    min_leaf = -1
    min_priority = -1
    for q1 in graph.nodes(): 
        if q1 in cut or q1 == target_qubit:
            continue
        q2 = graph.neighbors(q1)[0]

        # Check 2 qubit options
        gates, priority, etype = resolve_2qubits((q1,q2), node_types)
        if priority != -1:
            if min_priority == -1 or min_priority > priority:
                min_gates = gates
                min_priority = priority
                min_leaf = q1
        # Check 3 qubit options
        qubits3 = [q3 for q3 in graph.neighbors(q2) if q3 != q1]
        for q3 in qubits3:
            gates, priority,etype = resolve_3qubits((q1,q2,q3), node_types)
            if priority != -1:
                if min_priority == -1 or min_priority > priority:
                    min_gates = gates
                    min_priority = priority
                    min_leaf = q1
    if min_gates == []:
        print('ERROR. no edge options found. graph has nodes:', graph.nodes(), 'edges:', graph.edges())
        print('target qubit:', target_qubit)
        for n in graph.nodes():
            print('node', n, 'type', node_types[n])
        input()
    return min_gates, min_leaf

