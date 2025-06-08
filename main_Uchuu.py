# %%
import os

# %%
import os
os.environ["CUDA_DEVICE_ORDER"] ="PCI_BUS_ID"  
from Setup import *
import Dataset_Uniform
import Networks_NF
import Data_Util
import torch
from torch_geometric.loader import DataLoader
from Networks_NF import *

import multiprocessing as mp


train_dataset = []
for i in range(240):
    print(i, flush=True)
    try:
        train_dataset += torch.load(dataset_storage_path+ f"{dataset_name}/train_dataset_{dataset_name}_{i}.pt")
        # breakpoint()
    except:
        print("Error in loading", i)
        continue


node_features_mean = torch.tensor([7.2911e-09, 1.3524e-01, 3.1419e+00])
node_features_std = torch.tensor([3.9630e+02, 1.0314e-01, 1.8525e+00]) 
global_features_mean = torch.tensor([0.3820]) 
global_features_std = torch.tensor([0.1674])


for data in train_dataset:
    data.u = data.u[0][0].reshape(1, -1)

    data.x = (data.x - node_features_mean) / node_features_std
    data.u = (data.u - global_features_mean) / global_features_std




validation_dataset = []
for i in range(240):
    try:
        validation_dataset += torch.load(dataset_storage_path+ f"{dataset_name}/val_dataset_{dataset_name}_{i}.pt")
        print(i, flush=True)
    except:
        print("Error in loading", i)
        continue

for data in validation_dataset:
    data.u = data.u[0][0].reshape(1, -1)


    data.x = (data.x - node_features_mean) / node_features_std
    data.u = (data.u - global_features_mean) / global_features_std


train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=40)

validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=True, num_workers=40)



input_size = train_loader.dataset[0].x.shape[1]
hidden_size = 512
output_size = 8
input_size, output_size

model = Networks_NF.DeepSets(input_size, hidden_size, output_size, 3, global_dim = 1)


# %%
dist_x2_given_x1, conditional_transforms = Networks_NF.create_condDist(1, 8, 32, [32,32], device)
module = torch.nn.ModuleList(conditional_transforms).to(device)
combined_parameters = list(model.parameters()) + list(module.parameters())

optimizer = torch.optim.Adam(combined_parameters, lr=0.001)
criterion = nn.MSELoss()

model = model.to(device)
num_epochs = 150
epoch = 0

k = 0.33
b = -1.95

minimum_valid_loss = 1000

# %%
for i in range(1, num_epochs + 1):
    epoch = epoch + 1
    train_loss, valid_loss = Networks_NF.train(dist_x2_given_x1 ,model, k, b, train_loader, validation_loader, optimizer, criterion, epoch, moment=True)
    
    if valid_loss < minimum_valid_loss:
        minimum_valid_loss = valid_loss

        print(f'Saving model with validation loss: {valid_loss:.4f}', flush=True)

        torch.save(model.state_dict(), model_storage_path + f"model_{study_name}.pt")
        torch.save(dist_x2_given_x1, model_storage_path + f"dist_{study_name}.pt")
        torch.save(module.state_dict(), model_storage_path + f"module_{study_name}.pt")
        
    print(f'Epoch: {epoch}, Train Loss: {train_loss:.4f}, Validation Loss: {valid_loss:.4f}', flush=True)



loss, targets, predicts, originals, v_dises, flowSample = Networks_NF.evaluate(dist_x2_given_x1,model, k, b, validation_loader, criterion)

print(f'Validation Loss: {loss:.4f}')
