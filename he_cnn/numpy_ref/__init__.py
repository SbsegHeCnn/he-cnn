"""Pure-NumPy reference implementations of the HE-friendly forward pass.

These are the golden reference for the OpenFHE port: they use the same
.npz weights that flow into OpenFHE and reproduce the polynomial CNN's
PyTorch logits to within float32 noise. No PyTorch import in this
package.
"""
