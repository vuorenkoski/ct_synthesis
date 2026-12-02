# Python scripts to benchmark algorithms for syntheisisng Cliffored circuit from Clifford tableau

## Proposed

```
pip install qiskit stim
python3 pauliopt_bm.py
```

## Pauliopt
D. Winderl, Q. Huang, A. Meijer–van de Griend, R. Yeung (2024) Architecture-Aware Synthesis of Stabilizer Circuits from Clifford Tableaus <https://arxiv.org/abs/2309.08972>

```
pip install git+https://github.com/hashberg-io/pauliopt.git@main
pip install qiskit stim
python3 pauliopt_bm.py
```

## Qiskit A-G
S. Aaronson, D. Gottesman (2004) Improved Simulation of Stabilizer Circuits, Phys. Rev. A 70, 052328 <https://arxiv.org/abs/2105.02291>

```
pip install qiskit stim
python qiskit_ag_bm.py 
```

## Qiskit B
S. Bravyi, S. Hu, D. Maslov, R. Shaydulin (2021) Clifford Circuit Optimization with Templates and Symbolic Pauli Gates <https://quantum.cloud.ibm.com/docs/en/api/qiskit/synthesis>

```
pip install qiskit stim
python qiskit_b_bm.py 
```

## Rustiq
T. Goubault de Brugière, S. Martiel, C. Vuillot (2025) A graph-state based synthesis framework for Clifford isometries <https://arxiv.org/abs/2212.06928>

```
pip install git+https://github.com/smartiel/rustiq.git@main
pip install qiskit stim
python rustiq_bm.py 
```

## STIM
E. van den Berg (2021) A simple method for sampling random Clifford operators <https://arxiv.org/abs/2008.06011>

```
pip install stim qiskit
python stim_bm.py 
```

## TKET
A. Fagan, R. Duncan (2018) Optimising Clifford Circuits with Quantomatic <https://arxiv.org/abs/1901.10114>
```
pip install pytket stim
python tket_bm.py 
```


