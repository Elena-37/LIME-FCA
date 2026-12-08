# PS-LIME: local explanations of a black box with concept lattices
 
LIME explains one prediction of a complex model with a simple local linear model. Here the linear model is replaced by a **local concept lattice** built with interval pattern structures. An explanation becomes a short rule (a concept), and the lattice shows which conditions of the rule matter and which do not.
 
**Research question:** can the local linear surrogate of LIME be replaced by a local concept lattice, keeping fidelity to the black box and giving a more structured explanation?
 
## Dataset
 
[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand): 119,390 bookings from two hotels in Portugal.
 
- **Target:** `is_canceled` — will the booking be canceled (29.5% yes).
- **Features (13):** lead time, number of nights, adults, kids, price per night, previous cancellations, previous non-canceled bookings, special requests, hotel type, deposit type, sales channel, customer type, returning guest.
- **Leakage removed:** columns known only after the booking (`reservation_status`, `assigned_room_type` and others).
- **Cleaning:** impossible bookings (0 adults, 0 nights, price ≤ 0 or > 1000 €) and duplicates are removed. 77,904 bookings remain.

## Notebooks
 
| notebook | what it does |
|---|---|
| `01_eda_and_blackbox` | removes leaky columns, cleans the data, EDA, trains the black boxes: Random Forest (main), MLP, logistic regression (baseline) |
| `02_local_contexts` | one booking step by step: neighborhood → pseudo-labels → pattern structure → lattice fragment → selected concept |
| `03_ps_lime_explanations` | the full pipeline on 8 bookings: quality metrics, comparison with LIME and a local tree, neighborhood strategies, pure vs α-weak concepts, selection scores, stability, counterfactuals, a second black box (MLP) |
 
## Key results
 
Black box: Random Forest, accuracy 0.779, F1 0.550, ROC-AUC 0.799 (logistic regression: 0.760 / 0.454 / 0.756).
 
| method | fidelity, all 8 | fidelity, 6 successful | correct on x itself |
|---|---|---|---|
| Local tree (depth 3) | 0.945 | 0.972 | 7 / 8 |
| LIME (5 features) | 0.885 | 0.957 | 6 / 8 |
| **PS-LIME** | 0.818 | 0.941 | **8 / 8** |
| Constant "always f(x)" | 0.751 | 0.851 | 8 / 8 |
 
- Where the booking lies in a stable region, PS-LIME is close to LIME (0.941 vs 0.957) and gives a rule of 3 conditions instead of 5 weights.
- PS-LIME is always correct on the explained booking. LIME is wrong on 2 bookings and the tree on 1, although their fidelity there is high.
- The lattice shows which condition matters. Example: removing `previous_cancellations ≥ 1` drops purity from 1.00 to 0.78, while removing the other two conditions changes nothing.
- 2 of 8 bookings (near the decision boundary) cannot be explained: no concept has purity ≥ 0.9. This is a useful warning that the model is unstable there.
- Pure concepts are rare; α = 0.9 works best. The core of each explanation is stable across random seeds.
- The model's local drivers match common sense: previous cancellations, no special requests, online bookings, deposit type.
 
