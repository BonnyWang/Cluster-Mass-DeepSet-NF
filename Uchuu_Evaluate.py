from Setup import *
from Networks_NF import device

import torch
import torch.nn as nn

import Dataset_Original_Dist
import Networks_NF
import Data_Util
import torch

from torch_geometric.loader import DataLoader



test_dataset = []
for i in range(240):
    try:
        test_dataset += torch.load(dataset_storage_path+ f"{dataset_name}/test_dataset_{dataset_name}_{i}.pt")
        if i%10 == 0:
            print(i)
    except:
        print(f"test_dataset_{study_name}_{i}.pt not found")
        continue


node_features_mean = torch.tensor([7.2911e-09, 1.3524e-01, 3.1419e+00])
node_features_std = torch.tensor([3.9630e+02, 1.0314e-01, 1.8525e+00]) 
global_features_mean = torch.tensor([0.3820]) 
global_features_std = torch.tensor([0.1674])


for data in test_dataset:
    data.x = (data.x - node_features_mean) / node_features_std
    data.u[0][0] = (data.u[0][0] - global_features_mean) / global_features_std


test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, num_workers=40)


input_size = 3
hidden_size = 512
output_size = 8
input_size, output_size
model = Networks_NF.DeepSets(input_size, hidden_size, output_size, 3, global_dim = 1)

dist_x2_given_x1, conditional_transforms = Networks_NF.create_condDist(1, 8, 32, [32,32], device)
module = torch.nn.ModuleList(conditional_transforms).to(device)
combined_parameters = list(model.parameters()) + list(module.parameters())

optimizer = torch.optim.Adam(combined_parameters, lr=0.0001)
criterion = nn.MSELoss()

model = model.to(device)

k = 0.33
b = -1.95


model.load_state_dict(torch.load(model_storage_path + f"/model_{study_name}.pt"))
module.load_state_dict(torch.load(model_storage_path + f"/module_{study_name}.pt"))
dist_x2_given_x1 = torch.load(model_storage_path + f"/dist_{study_name}.pt")


loss, targets, predicts, originals, v_dises, flowSample, richness, concentration = Networks_NF.evaluate(dist_x2_given_x1,model, k, b, test_loader)

print(loss)

# save 


torch.save(targets, "./Results/"+f"{study_name}_targets.pt")
torch.save(predicts, "./Results/"+f"{study_name}_predicts.pt")
torch.save(originals, "./Results/"+f"{study_name}_originals.pt")
torch.save(concentration, "./Results/"+f"{study_name}_concentration.pt")
torch.save(flowSample, "./Results/"+f"{study_name}_flowSample.pt")
