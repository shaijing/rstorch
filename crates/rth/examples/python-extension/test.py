import rth_ext
import torch
print(rth_ext.__file__)

t = torch.tensor([[1., -1.], [1., -1.]])
print(t)
print(rth_ext.add_one(t))
