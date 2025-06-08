from Setup import *
from Data_Util import *
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import multiprocessing as mp
import torch
from collections import Counter
import matplotlib.pyplot as plt

from multiprocessing import Pool



def split_dataset(dataset):
    # Shuffle the dataset
    
    rng=np.random.default_rng(137)
    rng.shuffle(dataset)
    
    train_ratio = 0.7
    val_ratio = 0.15
    test_ratio = 0.15

    num_train = int(train_ratio * len(dataset))
    num_val = int(val_ratio * len(dataset))
    num_test = len(dataset) - num_train - num_val

    train_dataset = dataset[:num_train]
    val_dataset = dataset[num_train:num_train + num_val]
    test_dataset = dataset[num_train + num_val:]
    
    return train_dataset, val_dataset, test_dataset


def create_data(data, start, end, filtered_haloMasses, filtered_haloPos, filtered_Concentration, isUchuu, i):
    los = get_los()
    try:
        v_los, radial_distance, angle, dispersion_v_los, ellipticity, fraction_inside = get_subhalo_features(data, start, end, los, filtered_haloPos[i], isUchuu)
        
    except:
        print("Error in halo: ", i)
        return None
    
    NSubhalos = end - start + 1
    
    features = np.vstack((v_los, radial_distance, angle))

    # replace the fraction inside with the actual concentration
    concentration = filtered_Concentration[i]
    fraction_inside = concentration

    global_features = np.vstack((ellipticity, fraction_inside))
    
    haloData = Data(x = torch.tensor(features.T, dtype=torch.float32), y = torch.tensor([filtered_haloMasses[i]], dtype=torch.float32).unsqueeze(1), u = torch.tensor(global_features.T, dtype=torch.float32) , v_dis = torch.tensor([dispersion_v_los], dtype=torch.float32).unsqueeze(1), richness=torch.tensor([NSubhalos], dtype=torch.float32).unsqueeze(1))
    
    return haloData, v_los, radial_distance, angle, dispersion_v_los, ellipticity, fraction_inside

def get_data_bins(data):
    # for data augmentation with uniform distribution
    HaloMass = data["Halos/Mass"][:]
    HaloMass = np.log10(HaloMass)
    massdensity, massbins,_ = plt.hist(HaloMass, bins=30, density=True)
    
    # normalize the massdensity to be sum to 1
    massdensity = massdensity / massdensity.sum()
    
    # To all have the same number count of halos as the 14-14.08 bin
    normalize_factor = 1/massdensity[13]
    renormalized_massdensity = massdensity * normalize_factor
    
    return massbins, renormalized_massdensity

def create_dataset(isUchuu = False, rank = 0):
        
    data = get_data()
    
    if isUchuu:
        HaloMasses = data['Halos/Mass'][:] 
    else:
        HaloMasses = data['Halos/Mass'][:]*1e10
    # print range of HaloMasses
    
    HaloPos = data['Halos/Pos'][:]
    
    # Select indexes where halo mass greater than 1e13
    
    # If is not Uchuu:
    idx = np.where(HaloMasses > 1e13)[0]
    print(idx.shape)
    
    
    
    filtered_haloMasses = HaloMasses[idx]
    filtered_start_index = data['Indexes/Start'][idx]
    filtered_end_index = data['Indexes/End'][idx]
    filtered_haloPos = HaloPos[idx]
    
    filtered_Rs = data['/Halos/Rs_Klypin'][idx]
    filtered_Rvir = data['/Halos/Rvir'][idx]
    filtered_Concentration = filtered_Rvir / filtered_Rs
    
    
    n_perCPU = len(idx) // n_cpu
    start_idx = rank * n_perCPU
    end_idx = (rank + 1) * n_perCPU
    if end_idx > len(idx):
        end_idx = len(idx)

    # For parallelism
    filtered_haloMasses = filtered_haloMasses[start_idx:end_idx]
    filtered_start_index = filtered_start_index[start_idx:end_idx]
    filtered_end_index = filtered_end_index[start_idx:end_idx]
    filtered_haloPos = filtered_haloPos[start_idx:end_idx]
    filtered_Concentration = filtered_Concentration[start_idx:end_idx]
        
    coresponding_subhalo_v_los_dispersion = np.zeros(len(idx))
    
    train_dataset = []
    val_dataset = []
    test_dataset = []
    
    
    train_start, valid_start, test_start = split_dataset(filtered_start_index)
    train_end, valid_end, test_end = split_dataset(filtered_end_index)
    
    filtered_haloMasses_train, filtered_haloMasses_val, filtered_haloMasses_test = split_dataset(filtered_haloMasses)
    
    filtered_haloPos_train, filtered_haloPos_val, filtered_haloPos_test = split_dataset(filtered_haloPos)

    filtered_Concentration_train, filtered_Concentration_val, filtered_Concentration_test = split_dataset(filtered_Concentration)
    
    
    # This is for data augmentation
    mass_bins, mass_density = get_data_bins(data)
    
    for i, (start, end) in enumerate(zip(train_start, train_end)):
        # print progress
        if i % 100 == 0:
            print("Progress: ", i, " / ", len(filtered_haloMasses), flush=True)
        
        # Data Augmentation
        m_haloMass = filtered_haloMasses_train[i]
        m_haloMass_index = np.digitize(np.log10(m_haloMass), mass_bins)
        
        if m_haloMass_index > 30:
            m_haloMass_index = 30
        
        target_freq = 1/mass_density[m_haloMass_index-1]

        
        if target_freq < 1:
            if np.random.uniform(0,1) <= target_freq:
                Augmentation = 1
            else:
                Augmentation = 0
        else:
            Augmentation = int(target_freq)
            if np.random.uniform(0,1) < (target_freq - Augmentation):
                Augmentation += 1
        
    
        for n_external_augmentation in range(5):
            for j in range(Augmentation):
                try:
                    haloData, v_los, radial_distance, angle, dispersion_v_los, ellipticity, fraction_inside = create_data(data, start, end, filtered_haloMasses_train, filtered_haloPos_train, filtered_Concentration_train, isUchuu, i)
                except:
                    print("Error in halo: ", i)
                    continue

                train_dataset.append(haloData)
        
        
        
    for i, (start, end) in enumerate(zip(valid_start, valid_end)):
        
        m_haloMass = filtered_haloMasses_val[i]
        m_haloMass_index = np.digitize(np.log10(m_haloMass), mass_bins)
        
        if m_haloMass_index > 30:
            m_haloMass_index = 30
        
        target_freq = 1/mass_density[m_haloMass_index-1]
        
        if target_freq < 1:
            if np.random.uniform(0,1) <= target_freq:
                Augmentation = 1
            else:
                Augmentation = 0
        else:
            Augmentation = int(target_freq)
            if np.random.uniform(0,1) < (target_freq - Augmentation):
                Augmentation += 1
        


        for n_external_augmentation in range(5):
            for j in range(Augmentation):
                try:
                    haloData, v_los, radial_distance, angle, dispersion_v_los, ellipticity, fraction_inside = create_data(data, start, end, filtered_haloMasses_val, filtered_haloPos_val, filtered_Concentration_val, isUchuu,i)
                except:
                    print("Error in halo: ", i)
                    continue

                val_dataset.append(haloData)
        
    
    for i, (start, end) in enumerate(zip(test_start, test_end)):
        # print progress
        if i % 100 == 0:
            print("Progress: ", i, " / ", len(filtered_haloMasses_test), flush=True)
        
        try:
            haloData, v_los, radial_distance, angle, dispersion_v_los, ellipticity, fraction_inside = create_data(data, start, end, filtered_haloMasses_test, filtered_haloPos_test, filtered_Concentration_test, isUchuu, i)
        except:
            print("Error in halo: ", i)
            continue
        
        test_dataset.append(haloData)
        
        
    
    
    # save the datasets
    torch.save(train_dataset, dataset_storage_path+f'train_dataset_{study_name}_{rank}.pt')
    torch.save(val_dataset, dataset_storage_path+f'val_dataset_{study_name}_{rank}.pt')
    torch.save(test_dataset, dataset_storage_path+f'test_dataset_{study_name}_{rank}.pt')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)
    
    # random value for k and b since we do not perform regressionn here anymore

    k = 1
    b = 1
    
    
    return train_loader, val_loader, test_loader, filtered_haloMasses, coresponding_subhalo_v_los_dispersion, k, b
    
if __name__ == "__main__":
    with Pool(n_cpu) as p:
        p.starmap(create_dataset, [(True, i) for i in range(n_cpu)])
    print("Done")

    
    