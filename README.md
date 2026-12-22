# AI_ML-Biomolecule-Journey
# Day 1 Notes: Turning Molecules into PyTorch Tensors (Dec 22, 2026)

## 1. Core Pipeline (Chemistry -> Machine Learning)
- **SMILES String:** 1D text representation of a molecule's atoms and bonds (like FASTA for small molecules).
- **RDKit (`Chem.MolFromSmiles`):** Parses SMILES into a molecular graph to calculate chemical properties.
- **Molecular Descriptors (`MW`, `TPSA`, `HBD`, `HBA`):** Single numbers describing whole-molecule physical properties.
- **Morgan Fingerprint (`1024` bits):** A 1,024-item binary (`0` or `1`) checklist indicating which local atomic neighborhoods/functional groups are present (e.g., purine ring, 2'-F, 2'-OMe).
- **PyTorch Tensor (`X`):** A GPU-ready numerical table of shape `[N_molecules, N_features]` (today: `[4, 1028]`).

## 2. PyTorch Tensor Basics (Think: Coordinate & Feature Tables)
- **Create:** `torch.tensor(data, dtype=torch.float32)` (use `float32` for features/coordinates, `long` for integer labels).
- **Inspect Shape:** `X.shape` -> always check `[rows, columns]` first when debugging.
- **Index & Slice (`0`-indexed):**
  - `X[0]` -> Row 0 (all features of the 1st molecule).
  - `X[:, 0]` -> Column 0 (1st feature across all molecules; `:` means "all").
  - `X[1:3]` -> Rows 1 and 2 (stops before index 3).
- **Table Math:**
  - **Broadcasting:** `coords + torch.tensor([2.0, 0.0, 0.0])` adds a 1D shift to every row automatically (no `for` loop needed).
  - **`dim=0` vs `dim=1`:** `dim=0` computes down rows (column averages); `dim=1` computes across columns (row totals).
  - **Matrix Multiplication (`@`):** `[4, 3] @ [3, 1] -> [4, 1]` (core operation of neural network layers).
  - **Autograd (`requires_grad=True`):** Automatically computes derivatives ($\partial E / \partial x$), just like calculating MD forces from potential energy.
