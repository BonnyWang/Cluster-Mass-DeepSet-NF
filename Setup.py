import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform_direction
from skimage.measure import EllipseModel
from mpl_toolkits.mplot3d import Axes3D

data_path = ""
dataset_storage_path = ""
model_storage_path = ""


BoxSize = 2000.0 # For Ucchuu in Mpc/h

batch_size = 512

augmentation_degree = 1

dataset_name = "Augmented_5"

study_name = "Augmented_5_NormalizedFeature"

n_cpu = 100
