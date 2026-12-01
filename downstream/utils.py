import torch
import torch.nn as nn
import numpy as np
import os
from tqdm import tqdm
import pickle
import deepmimo as dm
from collections import defaultdict
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from math import pi
import zipfile
import shutil
import os, sys, logging, random, math, gc
from datetime import datetime
import torch.distributed as dist
from typing import Tuple, List, Dict, Any, Optional
import torch.nn.functional as F  

def calculate_patch_grid_size(N_ant: int, N_sub: int, patch_rows=1, patch_cols=16):
    """
    Calculates the 2D grid dimensions of the patches for a given channel size.

    Args:
        N_ant (int): Number of antenna rows in the channel matrix.
        N_sub (int): Number of subcarrier columns in the channel matrix.
        patch_rows (int): The row size of the patch (e.g., 1).
        patch_cols (int): The column size of the patch (e.g., 16).

    Returns:
        tuple: (N_ant_patches, N_sub_patches, Total_Patches)
    """
    import math
    
    # Calculate patches needed in the antenna (row) dimension
    N_ant_patches = math.ceil(N_ant / patch_rows)
    
    # Calculate patches needed in the subcarrier (column) dimension
    N_sub_patches = math.ceil(N_sub / patch_cols)
    
    Total_Patches = N_ant_patches * N_sub_patches
    
    return int(N_ant_patches), int(N_sub_patches), int(Total_Patches)
    
def generate_channels_and_labels(
    n_ant_bs=16,
    n_subcarriers=64,
    bs_idx=3,
    grid_idx=0,
    scenario_name=0,
    scenario_idx=None,
    rows=None,
    task="LosNlosClassification",
    n_beams=64
    ):
    """
    Generate wireless channel samples and task-specific labels for pre-training or evaluation.

    Args:
        n_ant_bs (int): Number of antennas at the base station. Defaults to 16.
        n_subcarriers (int): Number of subcarriers per channel. Defaults to 64.
        bs_idx (int): Index of the base station to generate data for. Defaults to 3.
        scenario_idx (int): Index of the scenario to select from available scenarios. Defaults to 0.
        task (str): Task for which to generate labels. Defaults to "LosNlosClassification".
        n_beams (int): Number of beams for beam-related tasks. Defaults to 64.

    Returns:
        tuple: A tuple containing:
            - channels (list of torch.Tensor): List of generated channel tensors.
            - labels (list): Corresponding task-specific labels.
    """
    if scenario_idx:
        scenario_name = dm.search({})[scenario_idx]
        
    channels, labels = dataset_generator(
        n_ant_bs=n_ant_bs,
        n_subcarriers=n_subcarriers,
        grid_idx=grid_idx,
        scenario_name=scenario_name,
        rows=rows,
        bs_idx=bs_idx,
        task=task,
        n_beams=n_beams
    )

    return channels, labels

def dataset_generator(
        n_ant_bs=32, 
        n_subcarriers=32, 
        scenario_name="city_0_newyork_3p5", 
        grid_idx=0,
        rows=None,
        bs_idx=1, 
        save_dir="data", 
        task="LosNlosClassification", 
        n_beams=64, 
        snr=None, 
        seed=42
        ):
    """
    Generate wireless channel data and task-specific labels using DeepMIMO dataset.

    Args:
        n_ant_bs (int): Number of antennas at the base station. Defaults to 32.
        n_subcarriers (int): Number of subcarriers per channel. Defaults to 32.
        scenario_name (str): Name of the scenario for data generation. Defaults to "city_0_newyork_3p5".
        bs_idx (int): Index of the base station to generate data for. Defaults to 1.
        save_dir (str): Directory to save generated data. Defaults to "data".
        task (str): Task for which to generate labels. Defaults to "LosNlosClassification".
        n_beams (int): Number of beams for beam-related tasks. Defaults to 64.
        snr (float, optional): Signal-to-noise ratio for adding Gaussian noise in robust beamforming task.
            Defaults to None.
        seed (int): Random seed for reproducibility in noise generation. Defaults to 42.

    Returns:
        tuple: A tuple containing:
            - cleaned_deepmimo_data (torch.Tensor): Cleaned channel data tensor.
            - labels (torch.Tensor or list): Task-specific labels or NaN-filled tensor if task is None.
    """ 
    os.makedirs(save_dir, exist_ok=True)
    print(f"\nGenerating data for scenario: {scenario_name}, BS #{bs_idx}")
    deepmimo_data = DeepMIMO_data_gen(scenario_name, 
                                      n_ant_bs, 
                                      1, n_subcarriers, 
                                      bs_idx=bs_idx, 
                                      row_indices=rows,
                                      grid_idx=grid_idx)
    if task is not None:
        labels = label_gen(deepmimo_data, task, scenario_name, bs_idx=bs_idx, n_beams=n_beams)
    else:
        n_channels = len(np.where(deepmimo_data.los != -1)[0])
        labels = np.nan * torch.ones(n_channels) 
    cleaned_deepmimo_data = deepmimo_data_cleaning(deepmimo_data)
    if snr is not None and task in["ChannelEstimation", "LosNlosClassification"]:
        cleaned_deepmimo_data = generate_gaussian_noise(cleaned_deepmimo_data, snr, seed=seed)
    return cleaned_deepmimo_data.squeeze(1), labels

def label_gen(data, task, scenario_name, bs_idx=1, n_beams=64):
    """
    Generate task-specific labels for wireless channel data.

    Args:
        data (object): DeepMIMO data object containing channel, LOS status, and receiver positions.
        task (str): Task for which to generate labels. Options: 'LosNlosClassification',
            'BeamPrediction', 'ChannelCharting', 'ChannelEstimation', 'ChannelInterpolation'.
        scenario_name (str): Name of the scenario for data generation.
        bs_idx (int): Index of the base station. Defaults to 1.
        n_beams (int): Number of beams for beam-related tasks. Defaults to 64.

    Returns:
        torch.Tensor: Task-specific labels for the valid data indices.
    """
    labels = 0
    idxs = np.where(data.los != -1)[0]

    if len(idxs) == 0: # Users with no path (do not need them for pre-training). You should set the task to None in train_lwm.py
        labels = np.full(data.n_ue, np.nan, dtype=float)

    else:        
        if task == 'LosNlosClassification':
            
            labels = data.los[idxs].astype(int)
            dm.plot_coverage(data.rx_pos[idxs], data.los[idxs], cbar_title='LoS status')
            
        elif task == 'BeamPrediction':
            
            parameters = get_parameters()
            n_users = len(data.channel)
            n_subbands = 1
            fov = 180

            # # Setup Beamformers
            # beam_angles = np.around(np.arange(-fov/2, fov/2+.1, fov/(n_beams-1)), 2)
            step = fov / n_beams
            beam_angles = np.around(
                np.arange(-fov/2 + step/2, fov/2, step), 2
            )

            F1 = np.array([dm.steering_vec(data.ch_params.bs_antenna.shape, phi=azi).squeeze()
                for azi in beam_angles])

            full_dbm = np.zeros((n_beams, n_subbands, n_users), dtype=float)
            for ue_idx in tqdm(range(n_users), desc='Computing the channel for each user'):
                if data.los[ue_idx] == -1:
                    full_dbm[:,:,ue_idx] = np.nan
                else:
                    chs = F1 @ data.channel[ue_idx]
                    full_linear = np.abs(np.mean(chs.squeeze().reshape((n_beams, n_subbands, -1)), axis=-1))
                    full_dbm[:,:,ue_idx] = np.around(20*np.log10(full_linear) + 30, 1)

            best_beams = np.argmax(np.mean(full_dbm,axis=1), axis=0)
            best_beams = best_beams.astype(float)
            best_beams[np.isnan(full_dbm[0,0,:])] = np.nan
            
            dm.plot_coverage(data.rx_pos[idxs], best_beams[idxs], bs_pos=data.tx_pos, 
                            bs_ori=parameters.bs_antenna.rotation*np.pi/180, 
                            cbar_title='Best beam index')
            
            labels = best_beams[idxs].astype(int)
            
        elif task == 'ChannelCharting':
            
            labels = torch.tensor(data.rx_pos[:,:2][idxs]).to(dtype=torch.float32)
            
        elif task == 'ChannelEstimation':
            
            channels = torch.tensor(data.channel[idxs]*1e6, dtype=torch.complex64).squeeze(1)
            labels = torch.stack((channels.real, channels.imag), dim=1) 
            
        elif task == 'ChannelInterpolation':
            
            channels = torch.tensor(data.channel[idxs]*1e6, dtype=torch.complex64).squeeze(1)
            labels = torch.stack((channels.real, channels.imag), dim=1)
    
        labels = torch.tensor(labels)
    
    return labels        

def generate_gaussian_noise(data, snr_db, seed=42):
    """
    Add complex Gaussian noise to channel data based on a specified signal-to-noise ratio (SNR).

    Args:
        data (torch.Tensor): Input complex-valued channel data with shape (n_samples, 1, n_ant, n_sc).
        snr_db (float): Signal-to-noise ratio in decibels.
        seed (int): Random seed for reproducibility of noise generation. Defaults to 42.

    Returns:
        torch.Tensor: Noisy channel data with the same shape as the input, with added complex Gaussian noise.
    """
    torch.manual_seed(seed) 
    data = data.squeeze(1)  # Shape: (n_samples, n_ant, n_sc)
    flat_data = data.view(data.size(0), -1)  
    
    # Compute signal power
    signal_power = torch.mean(flat_data.abs() ** 2, dim=1, keepdim=True)  
    snr_linear = 10 ** (snr_db / 10)  
    noise_power = signal_power / snr_linear  

    # Generate noise
    noise_real = torch.randn_like(flat_data.real) * torch.sqrt(noise_power / 2)
    noise_imag = torch.randn_like(flat_data.imag) * torch.sqrt(noise_power / 2)
    noise = torch.complex(noise_real, noise_imag) 

    # Reshape noise and add to data
    noise = noise.view_as(data)
    noisy_data = data + noise
    noisy_data = noisy_data.unsqueeze(1) 

    return noisy_data

# REMOVE ZERO CHANNELS AND SCALE
def deepmimo_data_cleaning(deepmimo_data):
    """
    Clean DeepMIMO channel data by removing invalid channels and scaling the valid ones.

    Args:
        deepmimo_data (object): DeepMIMO data object containing channel data and LOS status.

    Returns:
        torch.Tensor: Cleaned and scaled channel data as a complex-valued tensor with dtype torch.complex64.
    """
    idxs = np.where(deepmimo_data.los != -1)[0]
    cleaned_deepmimo_data = deepmimo_data.channel[idxs]
    return torch.tensor(cleaned_deepmimo_data, dtype=torch.complex64) * 1e6

def manual_unzip_scenario(scenario_name):
    """Manually unzip a downloaded scenario to avoid DeepMIMO corruption issues."""
    scenarios_dir = os.path.join(os.getcwd(), "deepmimo_scenarios")
    zip_path = os.path.join(scenarios_dir, f"{scenario_name}_downloaded.zip")
    scenario_path = os.path.join(scenarios_dir, scenario_name)
    
    # Remove existing unzipped folder if it exists
    if os.path.exists(scenario_path):
        print(f"Removing existing scenario folder: {scenario_path}")
        shutil.rmtree(scenario_path)
    
    # Manually unzip the downloaded file
    if os.path.exists(zip_path):
        print(f"Manually unzipping: {zip_path}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(scenarios_dir)
        print(f"Successfully extracted to: {scenario_path}")
        return True
    else:
        print(f"Zip file not found: {zip_path}")
        return False   


# Data Generation 
def DeepMIMO_data_gen(scenario, num_ant_hor, num_ant_vert, n_subcarriers, bs_idx, row_indices, grid_idx):
    """
    Generates wireless channel data for a specified DeepMIMO scenario and base station configuration.

    This function downloads and loads the specified DeepMIMO scenario, filters the users (if row_indices are given),
    and computes the MIMO channels using the provided antenna and subcarrier configuration. It also plots the
    line-of-sight (LoS) coverage map for visualization.

    Args:
        scenario (str): Name of the DeepMIMO scenario (e.g., 'o1_3p5').
        num_ant_hor (int): Number of horizontal antennas at the base station (for the UPA configuration).
        num_ant_vert (int): Number of vertical antennas at the base station.
        n_subcarriers (int): Number of subcarriers to simulate per user.
        bs_idx (int): Index of the base station to extract channels from.
        row_indices (list or None): List of user row indices to subset the dataset. If None, all users are included.

    Returns:
        object: A DeepMIMO data object containing:
            - Computed channel matrices for selected users and base station.
            - User metadata including location, LoS status, and other parameters.
            - Scenario-specific attributes for analysis and visualization.
    """
    parameters = get_parameters(num_ant_hor, num_ant_vert, n_subcarriers)
    dm.download(scenario)

    # Manual unzip for LWM scenarios to avoid corruption
    if "lwm" in scenario:
        manual_unzip_scenario(scenario)

    data = dm.load(scenario, tx_sets=[bs_idx], rx_sets=[grid_idx])
    
    if row_indices is not None:
        if 'o1b_3p5' in scenario:
            # For this dataset, we trust the indices are already correct (0 to N).
            # We skip 'get_row_idxs' which tries to map IDs and causes the crash.
            # Convert to integer array just in case
            row_idxs = row_indices.astype(int)
            data = data.subset(row_idxs)
            
        elif grid_idx == 0:
            row_idxs = data.get_row_idxs(row_indices) # example: row_indices = np.arange(40,60)
            data = data.subset(row_idxs)
        elif grid_idx == 1:
            if scenario == "o1_3p5":
                col_idxs = data.get_col_idxs(row_indices-2751)
                data = data.subset(col_idxs)
            elif scenario == "boston5G_3p5":
                row_idxs = data.get_row_idxs(row_indices-812)
                data = data.subset(row_idxs)
        elif grid_idx == 2:
            if scenario == "o1_3p5":
                col_idxs = data.get_col_idxs(row_indices-3852)
            data = data.subset(col_idxs)
    
    # data.plot_coverage(data.los)
    data.compute_channels(parameters)
    
    return data

def get_parameters(num_ant_hor=32, num_ant_vert=1, n_subcarriers=32):
    """
    Generate channel parameters for DeepMIMO dataset generation.

    Args:
        num_ant_hor (int): Number of horizontal antennas at the base station. Defaults to 32.
        num_ant_vert (int): Number of vertical antennas at the base station. Defaults to 1.
        n_subcarriers (int): Number of subcarriers per channel. Defaults to 32.
        bs_idx (int): Index of the base station. Defaults to 1.

    Returns:
        dm.ChannelGenParameters: Configured channel parameters object for DeepMIMO data generation.
    """
    # Create channel parameters with all options
    ch_params = dm.ChannelParameters()

    # Antenna parameters

    # Base station antenna parameters
    ch_params.bs_antenna.rotation = np.array([0, 0, -135])  # [az, el, pol] in degrees
    ch_params.bs_antenna.fov = np.array([360, 180])      # [az, el] in degrees
    ch_params.bs_antenna.shape = np.array([num_ant_hor, num_ant_vert])        # [horizontal, vertical] elements
    ch_params.bs_antenna.spacing = 0.5                   # Element spacing in wavelengths

    # User equipment antenna parameters
    ch_params.ue_antenna.rotation = np.array([0, 0, 0])  # [az, el, pol] in degrees
    ch_params.ue_antenna.fov = np.array([360, 180])      # [az, el] in degrees
    ch_params.ue_antenna.shape = np.array([1, 1])        # [horizontal, vertical] elements
    ch_params.ue_antenna.spacing = 0.5                   # Element spacing in wavelengths
    
    # Channel parameters
    ch_params.freq_domain = True  # Whether to compute frequency domain channels
    ch_params.num_paths = 20      # Number of paths

    # OFDM parameters
    subcarrier_spacing = 30e3                                 
    ch_params.ofdm.subcarriers = n_subcarriers                       # Number of subcarriers
    ch_params.ofdm.selected_subcarriers = np.arange(n_subcarriers)   # Which subcarriers to generate
    ch_params.ofdm.bandwidth = subcarrier_spacing * n_subcarriers    # Bandwidth in Hz
    ch_params.ofdm.rx_filter = 0     
    
    return ch_params

# def tokenizer_train(channels,
#                     max_len=513, 
#                     masking_percent=0.40, 
#                     mask=False, 
#                     seed=42):
#     """
#     Tokenize wireless channel data into patches and optionally apply masking.

#     Args:
#         channels (torch.Tensor or list): Input channel data to be tokenized.
#         max_len (int): Maximum sequence length for tokenized samples. Defaults to 513.
#         masking_percent (float): Percentage of patches to mask if mask is True. Defaults to 0.40.
#         mask (bool): Whether to apply masking to the tokenized samples. Defaults to False.
#         seed (int): Random seed for reproducibility in masking. Defaults to 42.

#     Returns:
#         dict or torch.Tensor: If mask is True, returns a dictionary mapping sequence lengths to lists
#             of tokenized samples. If mask is False, returns a tensor of stacked tokenized samples.
#     """
#     patches = [patch_maker(channel_set, patch_rows=4, patch_cols=4) for channel_set in channels]
#     patches = [patch for patch_list in patches for patch in patch_list]
#     print("\nTotal number of samples:", len(patches))
    
#     grouped_data = defaultdict(list)  # Group samples by sequence length
#     grouped_data_2 = []
    
#     for user_idx in tqdm(range(len(patches)), desc="Processing items"):
#         patch_size = patches[user_idx].shape[1]
#         n_patches = patches[user_idx].shape[0]
#         n_masks_half = int(masking_percent * n_patches)
        
#         word2id = {
#             '[CLS]': 0.2 * np.ones((patch_size)),
#             '[MASK]': 0.1 * np.ones((patch_size))
#         }
        
#         sample = make_sample(
#             user_idx, patches, word2id, n_patches, n_masks_half, patch_size, mask=mask, seed=seed
#         )
        
#         if mask:
#             seq_length = len(sample[0]) 
#             grouped_data[seq_length].append(sample)
#         else:
#             grouped_data_2.append(sample)
    
#     if mask:
#         normalized_grouped_data = {i: grouped_data[key] for i, key in enumerate(sorted(grouped_data.keys()))}
#     else: 
#         normalized_grouped_data = torch.stack(grouped_data_2, dim=0)
    
#     return normalized_grouped_data 

def tokenizer_train(channels,
                    max_len=513, 
                    masking_percent=0.75, 
                    mask=False, 
                    seed=42):
    """
    Tokenize wireless channel data into patches and optionally apply masking.

    If mask=False (WiMAE path) → returns a tensor [N, P, D] with CLS removed.
    If mask=True (legacy LWM path) → keeps old grouped output.
    """
    patches = [patch_maker(channel_set, patch_rows=1, patch_cols=16) for channel_set in channels]
    patches = [patch for patch_list in patches for patch in patch_list]
    print("\nTotal number of samples:", len(patches))
    
    grouped_data = defaultdict(list)
    grouped_data_2 = []
    
    for user_idx in tqdm(range(len(patches)), desc="Processing items"):
        patch_size = patches[user_idx].shape[1]
        n_patches  = patches[user_idx].shape[0]
        n_masks_half = int(masking_percent * n_patches)
        
        word2id = {
            '[CLS]': 0.2 * np.ones((patch_size), dtype=np.float32),
            '[MASK]': 0.1 * np.ones((patch_size), dtype=np.float32)
        }
        
        sample = make_sample(
            user_idx, patches, word2id,
            n_patches, n_masks_half, patch_size,
            mask=mask, seed=seed
        )
        
        if mask:
            seq_length = len(sample[0])
            grouped_data[seq_length].append(sample)
        else:
            grouped_data_2.append(sample)
    
    if mask:
        normalized_grouped_data = {i: grouped_data[key] for i, key in enumerate(sorted(grouped_data.keys()))}
    else:
        # bucket by patch length
        buckets = defaultdict(list)
        for sample in grouped_data_2:
            P = sample.shape[0]
            buckets[P].append(sample)
        # stack each bucket
        normalized_grouped_data = {P: torch.stack(samples, dim=0) for P, samples in buckets.items()}
        
    
    return normalized_grouped_data



def tokenizer(channels,
              max_len=513, 
              masking_percent=0.75, 
              mask=False, 
              seed=42):
    """
    Tokenize wireless channel data into patches and optionally apply masking.

    Args:
        channels (torch.Tensor or list): Input channel data to be tokenized.
        max_len (int): Maximum sequence length for tokenized samples. Defaults to 513.
        masking_percent (float): Percentage of patches to mask if mask is True. Defaults to 0.40.
        mask (bool): Whether to apply masking to the tokenized samples. Defaults to False.
        seed (int): Random seed for reproducibility in masking. Defaults to 42.

    Returns:
        dict or torch.Tensor: If mask is True, returns a dictionary mapping sequence lengths to lists
            of tokenized samples. If mask is False, returns a tensor of stacked tokenized samples.
    """
    patches = patch_maker(channels, patch_rows=1, patch_cols=16)
    print("\nTotal number of samples:", len(patches))
    
    grouped_data = defaultdict(list)  # Group samples by sequence length
    grouped_data_2 = []
    
    for user_idx in tqdm(range(len(patches)), desc="Processing items"):
        patch_size = patches[user_idx].shape[1]
        n_patches = patches[user_idx].shape[0]
        n_masks_half = int(masking_percent * n_patches)
        
        word2id = {
            '[CLS]': 0.2 * np.ones((patch_size)),
            '[MASK]': 0.1 * np.ones((patch_size))
        }
        
        sample = make_sample(
            user_idx, patches, word2id, n_patches, n_masks_half, patch_size, mask=mask, seed=seed
        )
        
        if mask:
            seq_length = len(sample[0]) 
            grouped_data[seq_length].append(sample)
        else:
            grouped_data_2.append(sample)
    
    if mask:
        normalized_grouped_data = {i: grouped_data[key] for i, key in enumerate(sorted(grouped_data.keys()))}
    else: 
        normalized_grouped_data = torch.stack(grouped_data_2, dim=0)
    
    return normalized_grouped_data 


def make_sample(user_idx, patch, word2id, n_patches, n_masks, patch_size, mask=False, seed=None):
    """
    Create a tokenized sample from patch data, optionally applying masking for a specific user.

    Args:
        user_idx (int): Index of the user whose patch data is to be processed.
        patch (numpy.ndarray or torch.Tensor): Patch data for all users.
        word2id (dict): Dictionary mapping special tokens ('[CLS]', '[MASK]') to their representations.
        n_patches (int): Number of patches in the input data.
        n_masks (int): Number of patches to mask if mask is True.
        patch_size (int): Size of each patch.
        mask (bool): Whether to apply masking to the sample. Defaults to True.
        seed (int, optional): Random seed for reproducibility in masking. Defaults to None.

    Returns:
        torch.Tensor or list: If mask is False, returns a tensor of input IDs with [CLS] prepended.
            If mask is True, returns a list containing input IDs, masked tokens, and masked positions.
    """
    if seed is not None:
        np.random.seed(seed)  
        
    # Step 1: Retrieve tokens and prepend [CLS]
    tokens = patch[user_idx]
    # input_ids = np.vstack((word2id['[CLS]'], tokens))
    input_ids = tokens

    # Step 2: Mask real and imaginary patches
    tokens_size = int(n_patches)  # int(n_patches / 2)
    masked_pos = np.random.choice(range(1, tokens_size), size=n_masks, replace=False)

    masked_tokens = []
    for pos in masked_pos:
        original_masked_tokens = input_ids[pos].copy()
        masked_tokens.append(original_masked_tokens)
        if mask:
            rnd_num = np.random.rand()
            if rnd_num < 0.1:
                input_ids[pos] = np.random.rand(patch_size)  # Replace with random values
            elif rnd_num < 0.9:
                input_ids[pos] = word2id['[MASK]']  # Replace with [MASK]
    
    if not mask:
        return torch.tensor(input_ids)
    else:
        return [input_ids, masked_tokens, masked_pos]
    
# Patch GENERATION
def patch_maker(original_ch, patch_rows=1, patch_cols=16):
    """
    Converts complex-valued channel matrices into flattened, interleaved real-imaginary patch embeddings.

    This function takes a batch of complex-valued 2D channel matrices (one per sample), splits the real 
    and imaginary components, interleaves them along the last dimension, and divides the result into
    non-overlapping patches of specified size. The output is a set of flattened patches per sample,
    ready for use in models like Transformers.

    Args:
        original_ch (np.ndarray): Input array of shape (n_samples, n_rows, n_cols) with complex values.
        patch_rows (int): Number of rows per patch. Default is 4.
        patch_cols (int): Number of columns per patch. Default is 4.

    Returns:
        np.ndarray: Array of shape (n_samples, n_patches, patch_rows * patch_cols * 2), where each patch
                    is flattened and contains interleaved real and imaginary parts.
    """
    # Step 1: Remove the singleton channel dimension
    n_samples, n_rows, n_cols = original_ch.shape  # Unpack shape
    # original_ch = original_ch[:, 0]  # Remove the singleton dimension

    #==========================================================================
    try:
        n_samples, n_rows, n_cols = original_ch.shape
    except Exception as e:
        print(f"[patch_maker] Failed to unpack shape. Input type: {type(original_ch)}, shape: {getattr(original_ch, 'shape', 'N/A')}")
        raise
    
    if n_samples == 0 or n_rows == 0 or n_cols == 0:
        print(f"[patch_maker] Invalid dimensions: n_samples={n_samples}, n_rows={n_rows}, n_cols={n_cols}")
        raise ValueError("Empty input dimensions")
    #==========================================================================

    
    # Step 2: Split into real and imaginary parts and interleave them
    flat_real = original_ch.real
    flat_imag = original_ch.imag

    # Interleave real and imaginary parts along the last axis
    interleaved = np.empty((n_samples, n_rows, n_cols * 2), dtype=np.float32)
    interleaved[:, :, 0::2] = flat_real
    interleaved[:, :, 1::2] = flat_imag

    # Step 3: Compute the number of patches along rows and columns
    n_patches_rows = int(np.ceil(n_rows / patch_rows))
    n_patches_cols = int(np.ceil(n_cols / patch_cols))

    # Step 4: Pad the matrix if necessary to make it divisible by patch size
    padded_rows = n_patches_rows * patch_rows - n_rows
    padded_cols = n_patches_cols * patch_cols - n_cols
    if padded_rows > 0 or padded_cols > 0:
        interleaved = np.pad(
            interleaved,
            ((0, 0), (0, padded_rows), (0, padded_cols * 2)),  # Double padding for interleaved axis
            mode='constant',
            constant_values=0,
        )

    # Step 5: Create patches by dividing into blocks
    n_samples, padded_rows, padded_cols = interleaved.shape
    padded_cols //= 2  # Adjust for interleaving (real and imaginary parts count as one)
    patches = []

    for i in range(0, padded_rows, patch_rows):
        for j in range(0, padded_cols, patch_cols):
            patch = interleaved[:, i:i + patch_rows, j * 2:(j + patch_cols) * 2]
            patches.append(patch.reshape(n_samples, -1))  # Flatten each patch

    # Step 6: Stack patches to form the final array
    # patches = np.stack(patches, axis=1)  # Shape: (num_samples, n_patches, patch_rows * patch_cols * 2)
    #==========================================================================
    try:
        patches = np.stack(patches, axis=1)
    except Exception as e:
        print(f"[patch_maker] np.stack failed. Patch count: {len(patches)}, patch shapes: {[p.shape for p in patches]}")
        raise
    #==========================================================================
    return patches

def patch_reconstructor(patches, original_rows, original_cols, patch_rows=1, patch_cols=16):
    """
    Reconstructs the original channel matrix with real and imaginary parts as separate channels using PyTorch.

    Args:
        patches (torch.Tensor): Patches of shape (n_samples, n_patches, patch_rows * patch_cols * 2)
        original_rows (int): Original number of rows (n_rows)
        original_cols (int): Original number of columns (n_cols)
        patch_rows (int): Number of rows per patch (default: 4)
        patch_cols (int): Number of columns per patch (default: 4)

    Returns:
        torch.Tensor: Reconstructed channel matrix of shape (n_samples, 2, original_rows, original_cols)
                     where channel 0 is real and channel 1 is imaginary
    """
    # Step 1: Extract dimensions
    n_samples, n_patches, patch_size = patches.shape
    assert patch_size == patch_rows * patch_cols * 2, "Patch size does not match patch_rows * patch_cols * 2"

    # Step 2: Compute the number of patches along rows and columns
    # Use integer division since no padding is needed
    n_patches_rows = math.ceil(original_rows / patch_rows)
    n_patches_cols = math.ceil(original_cols / patch_cols)
    # print(n_patches_rows)
    # print(n_patches_cols)
    assert n_patches == n_patches_rows * n_patches_cols, "Number of patches does not match expected grid"

    # Step 3: Reshape patches back into 2D blocks
    patches_2d = patches.reshape(n_samples, n_patches_rows, n_patches_cols, patch_rows, patch_cols * 2)

    # Step 4: Reconstruct the interleaved matrix
    # No padding, so use original dimensions directly
    interleaved = torch.zeros((n_samples, original_rows, original_cols * 2), dtype=torch.float32, device=patches.device)
    for i in range(n_patches_rows):
        for j in range(n_patches_cols):
            interleaved[:, i * patch_rows:(i + 1) * patch_rows, j * patch_cols * 2:(j + 1) * patch_cols * 2] = \
                patches_2d[:, i, j, :, :]

    # Step 5: De-interleave real and imaginary parts
    flat_real = interleaved[:, :, 0::2]
    flat_imag = interleaved[:, :, 1::2]

    # Step 6: Stack real and imaginary parts as separate channels along axis=1
    reconstructed = torch.stack((flat_real, flat_imag), dim=1)  # Shape: (n_samples, 2, original_rows, original_cols)

    return reconstructed

def create_train_dataloader(grouped_data, batch_size, shuffle):
    """
    Creates a dictionary of DataLoaders from grouped input data based on sequence lengths.

    This function processes pre-grouped training data where each key in the dictionary corresponds
    to a specific sequence length, and each value is a list of training samples. It converts the 
    data into PyTorch tensors and constructs a separate DataLoader for each sequence length.

    Args:
        grouped_data (dict): A dictionary where keys are sequence lengths (e.g., 1, 2, ..., T), and
                             values are lists of tuples (input_ids, masked_tokens, masked_pos).
        batch_size (int): Batch size to use for the DataLoaders.
        shuffle (bool): Whether to shuffle the data during loading.

    Returns:
        dict: A dictionary mapping each sequence length to its corresponding DataLoader.
    """
    dataloaders = {}

    for seq_length, group in grouped_data.items():
        
        print(f"dataloader in progress ...\nkey: {seq_length}")
        
        ## Uncomment the following line if you run out of memory during pre-training
        # batch_size = batch_size // 8 if seq_length >= 5 else batch_size
        
        # Unpack samples for the current group
        input_ids, masked_tokens, masked_pos = zip(*group)

        # Convert to tensors
        input_ids_tensor = torch.tensor(input_ids, dtype=torch.float32)
        masked_tokens_tensor = torch.tensor(masked_tokens, dtype=torch.float32)
        masked_pos_tensor = torch.tensor(masked_pos, dtype=torch.long)

        # Create TensorDataset and DataLoader
        dataset = TensorDataset(input_ids_tensor, masked_tokens_tensor, masked_pos_tensor)
        dataloaders[seq_length] = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)

    return dataloaders

# from torch.utils.data import DataLoader, TensorDataset

# def create_train_dataloader(grouped_data, batch_size, shuffle):
#     """
#     Creates a single DataLoader from grouped input data.

#     This function flattens all grouped training samples into one list, converts them
#     into PyTorch tensors, and returns a unified DataLoader.

#     Args:
#         grouped_data (dict): Dictionary where values are lists of tuples 
#                              (input_ids, masked_tokens, masked_pos).
#         batch_size (int): Batch size for the DataLoader.
#         shuffle (bool): Whether to shuffle the data.

#     Returns:
#         DataLoader: A unified DataLoader containing all samples.
#     """
#     all_input_ids = []
#     all_masked_tokens = []
#     all_masked_pos = []

#     for seq_length, group in grouped_data.items():
#         print(f"Flattening group with sequence length: {seq_length}")
#         input_ids, masked_tokens, masked_pos = zip(*group)
#         all_input_ids.extend(input_ids)
#         all_masked_tokens.extend(masked_tokens)
#         all_masked_pos.extend(masked_pos)

#     # Convert to tensors
#     input_ids_tensor = torch.tensor(all_input_ids, dtype=torch.float32)
#     masked_tokens_tensor = torch.tensor(all_masked_tokens, dtype=torch.float32)
#     masked_pos_tensor = torch.tensor(all_masked_pos, dtype=torch.long)

#     # Create unified dataset and DataLoader
#     dataset = TensorDataset(input_ids_tensor, masked_tokens_tensor, masked_pos_tensor)
#     dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)

#     return dataloader


def count_parameters(model):
    """
    Counts the number of trainable parameters in a PyTorch model.

    Args:
        model (torch.nn.Module): The model to inspect.

    Returns:
        int: Total number of trainable parameters (i.e., those with requires_grad=True).
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def top_k_accuracy(targets: np.ndarray, outputs: torch.Tensor, k: int = 1) -> float:
    """
    Computes the top-k accuracy.
    targets: (N,) array of true class indices
    outputs: (N, C) tensor of raw model logits
    """
    with torch.no_grad():
        # Get the indices of the top k highest probabilities
        _, pred = outputs.topk(k, dim=1, largest=True, sorted=True)
        pred = pred.t() # (k, N)
        
        # Convert targets to tensor and expand to match pred shape
        target_tensor = torch.from_numpy(np.array(targets)).to(outputs.device)
        correct = pred.eq(target_tensor.view(1, -1).expand_as(pred))
        
        # Sum correct predictions and divide by total
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return (correct_k / targets.shape[0]).item()
        
def nmse_loss(y_true, y_pred):
    """Compute Normalized Mean Squared Error (NMSE) using PyTorch.
    
    Args:
        y_true (torch.Tensor): Ground truth tensor.
        y_pred (torch.Tensor): Predicted tensor.
        
    Returns:
        torch.Tensor: NMSE value.
    """
    # Ensure inputs are torch tensors
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)
    
    # Compute NMSE: mean((y_true - y_pred)^2) / mean(y_true^2)
    squared_diff = torch.mean((y_true - y_pred) ** 2)
    squared_true = torch.mean(y_true ** 2)
    nmse = squared_diff / squared_true
    
    return nmse
    
def _unpatchify_tokens(tokens_2d, patch_rows=1, patch_cols=16, 
                       complex_last=True, return_phase=False):
    """
    tokens_2d: [K, D] with D = 2 * patch_rows * patch_cols
    Returns a single 2D canvas reshaped to a square (or near-square).
    """
    import math
    K, D = tokens_2d.shape
    expected_D = 2 * patch_rows * patch_cols
    assert D == expected_D, f"Got D={D}, expected {expected_D}"

    # reconstruct patches
    if complex_last:
        patch = tokens_2d.view(K, 2, patch_rows, patch_cols)
    else:
        patch = tokens_2d.view(K, patch_rows, patch_cols, 2).permute(0, 3, 1, 2)

    mags  = (patch[:, 0]**2 + patch[:, 1]**2).sqrt()
    phase = torch.atan2(patch[:, 1], patch[:, 0])

    # flatten all patches into 1D arrays
    flat_mag   = mags.reshape(-1)
    flat_phase = phase.reshape(-1)

    total = flat_mag.numel()

    # find best square-like dimensions
    H = int(math.floor(math.sqrt(total)))
    W = total // H
    H = total // W  # adjust for divisibility

    canvas_mag   = flat_mag[:H*W].reshape(H, W)
    canvas_phase = flat_phase[:H*W].reshape(H, W)

    return (canvas_mag, canvas_phase) if return_phase else canvas_mag


def save_random_best_visual(snapshot, out_dir, epoch, avg_val_mse,
                            patch_rows=1, patch_cols=16, complex_last=True):
    import os, random, matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    # Only WiMAE mode now
    if not all(k in snapshot for k in ("target", "recon")):
        raise ValueError("Snapshot must contain 'target' and 'recon'")

    target = snapshot["target"]
    recon  = snapshot["recon"]
    length = snapshot["length"]

    # make sure shape is [B, P, D]
    if target.dim() == 2:
        target = target.unsqueeze(0)
        recon  = recon.unsqueeze(0)
    B, P, D = target.shape
    b = random.randrange(B)

    gt_full    = target[b]   # [P, D]
    recon_full = recon[b]    # [P, D]

    # unpatchify into magnitude & phase grids
    gt_mag, gt_phase       = _unpatchify_tokens(gt_full,    patch_rows, patch_cols, complex_last, return_phase=True)
    recon_mag, recon_phase = _unpatchify_tokens(recon_full, patch_rows, patch_cols, complex_last, return_phase=True)
    err_mag   = (gt_mag - recon_mag).abs()
    err_phase = (gt_phase - recon_phase).abs()

    fname = os.path.join(
        out_dir,
        f"ep{epoch:03d}_len{length}_mse{avg_val_mse:.6f}.png"
    )

    fig, axs = plt.subplots(2, 3, figsize=(14, 8))

    # Magnitude row
    im0 = axs[0, 0].imshow(gt_mag.numpy(), cmap="viridis", aspect="auto")
    axs[0, 0].set_title("GT Magnitude"); axs[0, 0].axis("off")
    plt.colorbar(im0, ax=axs[0, 0], fraction=0.046, pad=0.04)

    im1 = axs[0, 1].imshow(recon_mag.numpy(), cmap="viridis", aspect="auto")
    axs[0, 1].set_title("Recon Magnitude"); axs[0, 1].axis("off")
    plt.colorbar(im1, ax=axs[0, 1], fraction=0.046, pad=0.04)

    im2 = axs[0, 2].imshow(err_mag.numpy(), cmap="magma", aspect="auto")
    axs[0, 2].set_title("Abs Error (Mag)"); axs[0, 2].axis("off")
    plt.colorbar(im2, ax=axs[0, 2], fraction=0.046, pad=0.04)

    # Phase row
    im3 = axs[1, 0].imshow(gt_phase.numpy(), cmap="twilight", aspect="auto")
    axs[1, 0].set_title("GT Phase (radians)"); axs[1, 0].axis("off")
    plt.colorbar(im3, ax=axs[1, 0], fraction=0.046, pad=0.04)

    im4 = axs[1, 1].imshow(recon_phase.numpy(), cmap="twilight", aspect="auto")
    axs[1, 1].set_title("Recon Phase (radians)"); axs[1, 1].axis("off")
    plt.colorbar(im4, ax=axs[1, 1], fraction=0.046, pad=0.04)

    im5 = axs[1, 2].imshow(err_phase.numpy(), cmap="magma", aspect="auto")
    axs[1, 2].set_title("Abs Error (Phase)"); axs[1, 2].axis("off")
    plt.colorbar(im5, ax=axs[1, 2], fraction=0.046, pad=0.04)

    plt.suptitle(f"Epoch {epoch} | Len {length} | MSE={avg_val_mse:.6f}")
    plt.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[Saved visual] {fname}")


def train_lwm(model, train_loaders, val_loaders, optimizer, scheduler, epochs,
              device, save_dir, log_file, accelerator):
    SAVE_EVERY_N_EPOCHS = 5
    # Create save directory if it doesn't exist (only on main process)
    if accelerator.is_main_process:
        os.makedirs(save_dir, exist_ok=True)

    # ----------------------------------------------------
    # Logger setup (only on main process)
    logger = None
    if accelerator.is_main_process:
        log_dir = "logs" # Centralized log directory
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "full_4x4_2d_plus_128.txt") # Consistent log file name

        logger = logging.getLogger("train_lwm")
        logger.setLevel(logging.INFO)
        logger.propagate = False # Prevent duplicate logging if root logger is configured

        # Ensure handlers are not added multiple times if function is called again
        if not logger.handlers:
            fh = logging.FileHandler(log_path, mode="w") # Overwrite log each run
            sh = logging.StreamHandler(sys.stdout)
            # More detailed format
            fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            fh.setFormatter(fmt)
            sh.setFormatter(fmt)
            logger.addHandler(fh)
            logger.addHandler(sh)
            logger.info("Logger initialized.")
        else:
             logger.info("Logger already initialized.")


    accelerator.wait_for_everyone() # Ensure all processes wait for setup

    # ----------------------------------------------------
    # Criterion (No need to prepare simple loss functions)
    criterion = nn.MSELoss(reduction="mean")

    # ----------------------------------------------------
    # Accelerator Prepare
    # Prepare model, optimizer, scheduler first
    model, optimizer, scheduler = accelerator.prepare(
        model, optimizer, scheduler
    )

    # Prepare DataLoaders (returns prepared loaders in place)
    loader_keys = list(train_loaders.keys()) # Get keys before modifying dicts
    for key in loader_keys:
        train_loaders[key] = accelerator.prepare(train_loaders[key])
        val_loaders[key] = accelerator.prepare(val_loaders[key])
    # ----------------------------------------------------

    train_mse_losses, val_mse_losses, val_nmse_losses = [], [], []
    val_epochs = []
    best_val_mse = float("inf")
    global_mse_training = 0.0 # Variable to store training MSE for saving filename

    if accelerator.is_main_process:
        logger.info("Starting training loop...")

    for epoch in range(epochs):
        # --------------------
        # Training
        model.train()
        train_mse_total_err_local, train_elements_total_local = 0.0, 0 # Use more descriptive names

        if accelerator.is_main_process:
            print(f"\nEpoch {epoch+1}/{epochs} [Training]") # Use print for epoch start, logger for results

        for length, train_loader in train_loaders.items():
            if accelerator.is_main_process:
                print(f"Processing sequences of length {length}") # Use print for progress within epoch
            # Correct tqdm usage with Accelerator
            progress_bar = tqdm(
                range(len(train_loader)),
                disable=not accelerator.is_local_main_process,
                desc=f"Epoch {epoch+1} Len {length} [Train]"
            )
            for step, batch in enumerate(train_loader):
                with accelerator.accumulate(model): # Handles gradient accumulation if enabled
                    optimizer.zero_grad()

                    x, (N_ant_b, N_sub_b) = batch
                    # No need for non_blocking=True with accelerator's default device placement
                    # x = x.to(device) # Accelerator handles device placement

                    pred, ids_keep = model(x, pretrain=True, N_ant_batch=N_ant_b, N_sub_batch=N_sub_b)

                    # Create a boolean mask for the *masked* patches
                    B, P, D = x.shape
                    mask = torch.ones(B, P, device=x.device, dtype=torch.bool)
                    mask.scatter_(dim=1, index=ids_keep, value=False) # Set visible patches to False
                    
                    # Compute loss only on masked elements
                    # F.mse_loss is equivalent to criterion (nn.MSELoss)
                    loss_full = F.mse_loss(pred, x, reduction='none') # [B, P, D]
                    
                    # Sum loss over masked elements and divide by the number of masked elements
                    loss = (loss_full * mask.unsqueeze(-1)).sum() / (mask.sum() * D + 1e-9)

                    accelerator.backward(loss)
                    optimizer.step()
                    scheduler.step() # Step scheduler at each optimization step

                    # --- Track metrics locally ---
                    # Use accelerator.gather to get loss across devices if needed,
                    # but summing local errors is usually sufficient for total epoch loss.
                    batch_error = loss.item() * x.numel() # Error for this local batch
                    train_mse_total_err_local += batch_error
                    train_elements_total_local += x.numel()

                    # Update tqdm postfix with running average for the current rank
                    current_local_mse = train_mse_total_err_local / max(train_elements_total_local, 1)
                    progress_bar.set_postfix({
                        "mse (local)": f"{current_local_mse:.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}"
                    })
                    progress_bar.update(1)

            progress_bar.close() # Close after iterating through loader

        # --- Gather Training Metrics ---
        err_tensor = torch.tensor([train_mse_total_err_local], device=device)
        cnt_tensor = torch.tensor([train_elements_total_local], device=device)

        # Use gather_for_metrics for potentially non-tensor losses in the future
        all_errs = accelerator.gather(err_tensor)
        all_cnts = accelerator.gather(cnt_tensor)

        if accelerator.is_main_process:
            tot_err_train = all_errs.sum().item()
            tot_cnt_train = all_cnts.sum().item()
            global_mse_training = tot_err_train / max(tot_cnt_train, 1) # Store for filename
            train_mse_losses.append(global_mse_training)
            logger.info(f"Epoch {epoch+1} — Train MSE (global): {global_mse_training:.6f}")

        # --- Cleanup Training Variables ---
        del err_tensor, cnt_tensor, all_errs, all_cnts
        # x, pred, loss should be out of scope or overwritten, but explicit del can help
        # Consider `del x, pred, loss` if memory is tight, though Python's GC should handle it.
        if 'batch' in locals(): del batch # Ensure batch from last iteration is deleted
        torch.cuda.empty_cache() # Clear cache on all ranks

        # --------------------
        # Validation
        accelerator.wait_for_everyone() # Sync before validation

        if epoch % 2 == 0: # Perform validation every 2 epochs
            model.eval()

            # Accumulators local to each process
            val_mse_err_local, val_elements_local, val_nmse_sum_local, val_samples_local = 0.0, 0, 0.0, 0
            viz_snapshot = None # Only rank 0 will populate

            with torch.no_grad():
                if accelerator.is_main_process:
                    logger.info(f"Epoch {epoch+1} [Validation]")

                for length, val_loader in val_loaders.items():
                    if accelerator.is_main_process:
                        print(f"Processing sequences of length {length}")

                    progress_bar_val = tqdm(
                        range(len(val_loader)),
                        disable=not accelerator.is_local_main_process,
                        desc=f"Epoch {epoch+1} Len {length} [Val]"
                    )
                    for step, batch in enumerate(val_loader):
                        x, (N_ant_b, N_sub_b) = batch
                        # x = x.to(device) # Accelerator handles device placement

                        pred, ids_keep = model(x, pretrain=True, N_ant_batch=N_ant_b, N_sub_batch=N_sub_b)

                        # Create a boolean mask for the *masked* patches
                        B, P, D = x.shape
                        mask = torch.ones(B, P, device=x.device, dtype=torch.bool)
                        mask.scatter_(dim=1, index=ids_keep, value=False)
                        
                        # Compute loss only on masked elements
                        loss_full = F.mse_loss(pred, x, reduction='none') # [B, P, D]
                        loss = (loss_full * mask.unsqueeze(-1)).sum() / (mask.sum() * D + 1e-9)
                        
                        # Track total error and element count *for masked elements only*
                        val_mse_err_local += (loss_full * mask.unsqueeze(-1)).sum().item()
                        val_elements_local += mask.sum().item() * D

                        # --- NMSE Calculation ---
                        # Keep on device for as long as possible
                        pred_detached = pred.detach()
                        x_detached = x.detach()
                        squared_diff_nmse = torch.mean((x_detached - pred_detached) ** 2)
                        squared_true_nmse = torch.mean(x_detached ** 2)
                        nmse_val = squared_diff_nmse / (squared_true_nmse + 1e-9) # Add epsilon

                        val_nmse_sum_local += nmse_val.item() * x.shape[0] # NMSE is per sample
                        val_samples_local += x.shape[0]

                        # --- Snapshot (only main process) ---
                        if accelerator.is_main_process and viz_snapshot is None and x.shape[0] > 0:
                            viz_snapshot = {
                                "target": x.detach().cpu(), # Move to CPU here
                                "recon": pred.detach().cpu(),
                                "length": length
                            }

                        current_local_val_mse = val_mse_err_local / max(val_elements_local, 1)
                        current_local_val_nmse = val_nmse_sum_local / max(val_samples_local, 1)
                        progress_bar_val.set_postfix({
                            "mse (local)": f"{current_local_val_mse:.4f}",
                            "nmse (local)": f"{current_local_val_nmse:.4f}"
                        })
                        progress_bar_val.update(1)

                    progress_bar_val.close()
            # --- End torch.no_grad() ---

            # --- Gather Validation Metrics ---
            metrics_tensor = torch.tensor([val_mse_err_local, val_elements_local, val_nmse_sum_local, val_samples_local], device=accelerator.device) # Use accelerator.device
            # gathered_metrics = accelerator.gather(metrics_tensor) # Shape: [N_GPUs * 4]
            # Use gather_for_metrics for potentially more complex metrics later
            gathered_metrics = accelerator.gather_for_metrics(metrics_tensor) # Still [N_GPUs * 4]

            # --- Final calculation & Actions on main process ONLY ---
            if accelerator.is_main_process:
                # Reshape gathered metrics to [N_GPUs, 4]
                try:
                    num_gpus = accelerator.num_processes
                    gathered_metrics_2d = gathered_metrics.view(num_gpus, 4)
                except Exception as e:
                     logger.error(f"Error reshaping gathered metrics: {e}")
                     logger.error(f"gathered_metrics shape: {gathered_metrics.shape}, num_gpus: {num_gpus}")
                     # Skip metric calculation if reshape fails
                     continue # Skip to next epoch


                total_val_mse_err = gathered_metrics_2d[:, 0].sum().item()
                total_val_elements = gathered_metrics_2d[:, 1].sum().item()
                total_val_nmse = gathered_metrics_2d[:, 2].sum().item()
                total_val_samples = gathered_metrics_2d[:, 3].sum().item()

                avg_val_mse = total_val_mse_err / max(total_val_elements, 1)
                avg_val_nmse = total_val_nmse / max(total_val_samples, 1)

                val_mse_losses.append(avg_val_mse)
                val_nmse_losses.append(avg_val_nmse)
                val_epochs.append(epoch + 1)

                logger.info(f"Epoch {epoch+1} — Validation MSE (global): {avg_val_mse:.6f}, NMSE (global): {avg_val_nmse:.6f}")


                # if avg_val_mse < best_val_mse:
                if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0 or avg_val_mse < best_val_mse:
                    best_val_mse = avg_val_mse
                    model_path = os.path.join(
                        save_dir,
                        f"lwm_epoch{epoch+1}_train{global_mse_training:.6f}_val{avg_val_mse:.6f}.pth"
                    )
                    # --- Saving ---
                    # Saving logic needs to handle distributed state correctly
                    # accelerator.save_state is preferred for full checkpointing
                    # For just the model, unwrap and save state_dict
                    unwrapped_model = accelerator.unwrap_model(model)
                    accelerator.save(unwrapped_model.state_dict(), model_path)
                    logger.info(f"Model saved: {model_path}")

                    # --- Visualization ---
                    plot2_dir = "best_recon_full_4x4_2d_plus_128"
                    os.makedirs(plot2_dir, exist_ok=True)
                    if viz_snapshot is not None:
                        try: # Add try-except around visualization
                            save_random_best_visual(
                                snapshot=viz_snapshot,
                                out_dir=plot2_dir,
                                epoch=epoch+1,
                                avg_val_mse=avg_val_mse,
                                patch_rows=1,
                                patch_cols=16
                            )
                        except Exception as e:
                            logger.error(f"Error saving visualization: {e}")

                # --- Plotting (still inside main process guard) ---
                plot_dir = "train_plots_full_4x4_2d_plus_128"
                os.makedirs(plot_dir, exist_ok=True)
                # ... (Keep all your plt.figure/plot/savefig calls here) ...
                 # Example: Train MSE Plot
                try:
                    plt.figure(figsize=(8, 5))
                    plt.plot(range(1, len(train_mse_losses) + 1), train_mse_losses, label="Train MSE", color='blue')
                    plt.xlabel("Epochs")
                    plt.ylabel("Train MSE")
                    plt.title("Training MSE Over Epochs")
                    plt.grid(True)
                    plt.legend()
                    plt.savefig(os.path.join(plot_dir, "train_mse_plot.png"), dpi=150)
                    plt.close()
                except Exception as e:
                    logger.error(f"Error plotting Train MSE: {e}")

                # Example: Validation MSE Plot (ensure lists are not empty)
                if val_mse_losses and val_epochs:
                     try:
                        plt.figure(figsize=(8, 5))
                        plt.plot(val_epochs, val_mse_losses, label="Validation MSE", color='green')
                        # ... rest of plotting code ...
                        plt.savefig(os.path.join(plot_dir, "val_mse_plot.png"), dpi=150)
                        plt.close()
                     except Exception as e:
                         logger.error(f"Error plotting Validation MSE: {e}")
                if val_mse_losses and val_epochs and train_mse_losses:
                    try:
                        plt.figure(figsize=(8, 5))
                        
                        # Plot training loss (x-axis is every epoch)
                        train_epochs = range(1, len(train_mse_losses) + 1)
                        plt.plot(train_epochs, train_mse_losses, label="Train MSE", color='blue', linestyle='-')
                        
                        # Plot validation loss (x-axis is val_epochs)
                        plt.plot(val_epochs, val_mse_losses, label="Validation MSE", color='green', linestyle='--', marker='o')
                        
                        plt.xlabel("Epochs")
                        plt.ylabel("MSE")
                        plt.title("Training and Validation MSE Over Epochs")
                        plt.grid(True)
                        plt.legend()
                        plt.savefig(os.path.join(plot_dir, "train_val_mse_plot.png"), dpi=150)
                        plt.close()
                    except Exception as e:
                        logger.error(f"Error plotting combined Train/Val MSE: {e}")
                    
                


            # --- End if accelerator.is_main_process ---
        # --- End if epoch % 2 == 0 ---

        # --- Log Learning Rate (Main process only) ---
        if accelerator.is_main_process:
            current_lr = scheduler.get_last_lr()[0] # Get current LR
            logger.info(f"Epoch {epoch+1} — Learning Rate: {current_lr:.6e}")


        # --- Explicit Cleanup before final sync ---
        # Cleanup variables that might exist only on rank 0
        if accelerator.is_main_process and 'viz_snapshot' in locals():
            del viz_snapshot
        # Cleanup tensors used in metric gathering on all ranks
        if 'metrics_tensor' in locals(): del metrics_tensor
        if 'gathered_metrics' in locals(): del gathered_metrics
        # gathered_metrics_2d only exists on rank 0
        if accelerator.is_main_process and 'gathered_metrics_2d' in locals(): del gathered_metrics_2d
        # Ensure batch is deleted if loop exited early
        if 'batch' in locals(): del batch
        torch.cuda.empty_cache() # All ranks clear cache

        # --- Final Synchronization for the epoch ---
        accelerator.wait_for_everyone() # Crucial barrier before next epoch

    # --- End of all epochs ---
    if accelerator.is_main_process:
        logger.info("Training loop finished.")
        print("Training and validation complete.") # Final confirmation print

    # Return the unwrapped model state dict (safer) or the model itself
    # Returning state_dict is often better if you just need the weights
    model_unwrapped = accelerator.unwrap_model(model)
    # return model_unwrapped.state_dict(), train_mse_losses, val_mse_losses, val_nmse_losses
    return model_unwrapped, train_mse_losses, val_mse_losses, val_nmse_losses # Return model if needed


def inference(model, tokens, batch_size=128, device="cuda"):
    """
    Runs inference using a trained model to extract embeddings from input tokens.

    This function processes the input tokens in batches (without shuffling), moves them to the 
    specified device, passes them through the model, and aggregates the outputs.

    Args:
        model (torch.nn.Module): The trained model used for inference.
        tokens (torch.Tensor): Input tensor of shape (N, ...) representing the tokenized data.
        batch_size (int, optional): Batch size for inference. Default is 128.
        device (str or torch.device, optional): Device to run inference on. Default is "cuda".

    Returns:
        torch.Tensor: A tensor of shape (N, D), where D is the embedding dimension produced by the model.
    """
    dataset = TensorDataset(tokens)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    embeddings = []
    model.eval()
    with torch.no_grad():
        with tqdm(dataloader, desc="Inference", unit="batch") as t:
            for batch in t:
                
                input_ids = batch[0].to(device)
                output = model(input_ids)
                embeddings.append(output)
                    
    output_total = torch.cat(embeddings, dim=0).float()
    return output_total

# In utils.py, function visualize_embeddings:

def visualize_embeddings(embeddings, labels=None, method="tsne", label=None, save_path=None):
    """
    Visualizes high-dimensional embeddings in 2D using PCA, UMAP, or t-SNE.
    ... (rest of docstring) ...
    """
    # to numpy
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.cpu().numpy()
    if labels is not None and isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    # --- FIX: Ensure reducer is always defined or an error is raised ---
    reducer = None # Initialize reducer to None
    m = method.lower()
    if m == "pca":
        # Ensure PCA is imported: from sklearn.decomposition import PCA
        try:
             from sklearn.decomposition import PCA
             reducer = PCA(n_components=2)
        except ImportError:
             print("Error: scikit-learn is required for PCA. Install it (`pip install scikit-learn`).")
             # Handle error gracefully - maybe return or plot without reduction if 1D/2D?
             # For now, let's raise to make the dependency clear.
             raise ImportError("scikit-learn not found, needed for PCA.")

    elif m == "umap":
        # Ensure UMAP is imported: import umap
        try:
            import umap
            reducer = umap.UMAP(n_components=8, n_neighbors=16, random_state=42, n_jobs=1, metric="cosine") # Add n_jobs=1 for potential determinism issues
        except ImportError:
            print("Error: umap-learn is required for UMAP. Install it (`pip install umap-learn`).")
            raise ImportError("umap-learn not found, needed for UMAP.")

    elif m == "tsne":
        # Ensure TSNE is imported: from sklearn.manifold import TSNE
        try:
             from sklearn.manifold import TSNE
             # Consider perplexity based on sample size if needed
             # perplexity_value = min(30, max(5, embeddings.shape[0] - 1))
             reducer = TSNE(n_components=2, random_state=42, init="pca", metric="cosine",perplexity=50) # , perplexity=perplexity_value)
        except ImportError:
             print("Error: scikit-learn is required for TSNE. Install it (`pip install scikit-learn`).")
             raise ImportError("scikit-learn not found, needed for TSNE.")

    else:
        # If method is invalid, raise the ValueError before trying to use reducer
        raise ValueError(f"Invalid method '{method}'. Choose 'pca', 'umap', or 'tsne'.")
    # --- END FIX ---


    # Check if reducer was successfully initialized before using it
    if reducer is None:
         # This should technically not be reached if the imports work and method is valid,
         # but serves as a safeguard.
         print(f"Error: Reducer for method '{method}' could not be initialized.")
         # Handle appropriately - maybe return or skip plotting
         return


    # Perform dimensionality reduction
    try:
        Z = reducer.fit_transform(embeddings)
    except Exception as e:
         print(f"Error during {method.upper()} fitting/transforming: {e}")
         print(f"Input embeddings shape: {embeddings.shape}")
         # Handle error - skip plotting
         plt.figure()
         plt.title(f"{label or 'Embedding Visualization'} ({method.upper()}) - Skipped (Error during reduction)")
         plt.text(0.5, 0.5, f"Error during {method.upper()}: {e}", ha='center', va='center')
         plt.show()
         return

    # ... (rest of the function: shape check, plotting logic remains the same) ...
    # Check the output shape of the reducer
    if Z.shape[1] != 2:
        print(f"WARNING: Dimensionality reduction ({method.upper()}) resulted in {Z.shape[1]} component(s), expected 2.")
        # ... (padding/skipping logic remains here) ...
    # --- Plotting ---
    plt.figure(figsize=(10, 8), dpi=300)
    
    if np.isnan(Z).any():
        print("CRITICAL WARNING: t-SNE produced NaNs.")
        plt.text(0.5, 0.5, "t-SNE Output is NaN", ha='center', va='center', fontsize=20, color='red')
    else:
        # if labels is not None:
        #     labels = labels.flatten()
        #     valid_mask = ~np.isnan(labels)
        #     Z = Z[valid_mask]
        #     labels = labels[valid_mask]

        #     unique_labels = np.sort(np.unique(labels))
            
        #     # Use 'turbo' for 63 classes to get distinct colors, 'tab10' for small sets
        #     cmap = plt.cm.turbo if len(unique_labels) > 10 else plt.cm.tab10
        #     norm = plt.Normalize(vmin=min(unique_labels), vmax=max(unique_labels))
            
        #     # Scatter plot (Notice we pass 'norm' here so colors match the legend exactly)
        #     scatter = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap=cmap, norm=norm, s=20, alpha=0.7)
            
        #     # COLORBAR COMPLETELY REMOVED
            
        #     from matplotlib.lines import Line2D
        #     legend_elements = [
        #         Line2D([0], [0], marker='o', color='w', label=f'Beam {int(i)}', 
        #                markerfacecolor=cmap(norm(i)), markersize=8) 
        #         for i in unique_labels
        #     ]
            
        #     # Dynamically calculate columns so a 63-class legend doesn't run off the page
        #     num_cols = 4 if len(unique_labels) > 30 else (2 if len(unique_labels) > 10 else 1)
            
        #     # Position legend safely to the right
        #     plt.legend(handles=legend_elements, 
        #                loc='upper left', 
        #                bbox_to_anchor=(1.02, 1.0), 
        #                title="Predicted Beams",
        #                ncol=num_cols)
        # else:
        #     plt.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.5, color='gray')
        # if labels is not None:
        #     labels = labels.flatten()
            
        #     # DeepMIMO uses: 1 = LoS, 0 = NLoS. -1 = Invalid (filter these)
        #     valid_mask = (labels == 0) | (labels == 1)
        #     Z_plot = Z[valid_mask]
        #     labels_plot = labels[valid_mask]
        
        #     plt.figure(figsize=(10, 8))
            
        #     # Explicit color mapping to match your physical plot
        #     # Blue (#1f77b4) for NLoS (0) and Orange (#ff7f0e) for LoS (1)
        #     colors = np.where(labels_plot == 1, '#ff7f0e', '#1f77b4')
            
        #     # Scatter plot
        #     plt.scatter(Z_plot[:, 0], Z_plot[:, 1], c=colors, s=15, alpha=0.6, edgecolors='none')
            
        #     # Correct t-SNE axis labels
        #     plt.xlabel("t-SNE Dimension 1", fontsize=12)
        #     plt.ylabel("t-SNE Dimension 2", fontsize=12)
        #     plt.title("t-SNE Clustering: Channel State (LoS vs NLoS)", fontsize=14, fontweight='bold')
        
        #     # Create the custom legend
        #     from matplotlib.lines import Line2D
        #     legend_elements = [
        #         Line2D([0], [0], marker='o', color='w', label='LoS', 
        #                markerfacecolor='#ff7f0e', markersize=10),
        #         Line2D([0], [0], marker='o', color='w', label='NLoS', 
        #                markerfacecolor='#1f77b4', markersize=10)
        #     ]
            
        #     plt.legend(handles=legend_elements, loc='best', title="Channel State")
        #     plt.grid(True, linestyle='--', alpha=0.3)
        
        # else:
        #     plt.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.5, color='gray')
        #     plt.xlabel("t-SNE Dimension 1")
        #     plt.ylabel("t-SNE Dimension 2")
        if labels is not None:
            labels = labels.flatten()
            valid_mask = ~np.isnan(labels.astype(float)) if labels.dtype != object else np.ones(len(labels), bool)
            Z_plot = Z[valid_mask]
            labels_plot = labels[valid_mask].astype(int)

            unique_labels = np.sort(np.unique(labels_plot))
            n_classes = len(unique_labels)

            # Auto-detect task: 2 classes (0/1) → LoS/NLoS, else → beam (or other multi-class)
            is_los_nlos = (n_classes <= 2 and set(unique_labels.tolist()).issubset({0, 1}))

            if is_los_nlos:
                colors = np.where(labels_plot == 1, '#ff7f0e', '#1f77b4')
                plt.scatter(Z_plot[:, 0], Z_plot[:, 1],
                            c=colors, s=15, alpha=0.6, edgecolors='none')
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], marker='o', color='w', label='LoS',
                           markerfacecolor='#ff7f0e', markersize=10),
                    Line2D([0], [0], marker='o', color='w', label='NLoS',
                           markerfacecolor='#1f77b4', markersize=10),
                ]
                plt.legend(handles=legend_elements, loc='best', title="Channel State")
                plt.title("t-SNE Clustering: LoS vs NLoS",
                          fontsize=14, fontweight='bold')
            else:
                # Beam prediction (or any multi-class)
                cmap = plt.cm.turbo if n_classes > 10 else plt.cm.tab10
                norm = plt.Normalize(vmin=int(unique_labels.min()),
                                     vmax=int(unique_labels.max()))
                plt.scatter(Z_plot[:, 0], Z_plot[:, 1],
                            c=labels_plot, cmap=cmap, norm=norm,
                            s=20, alpha=0.75, edgecolors='none')
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], marker='o', color='w',
                           label=f'Beam {int(i)}',
                           markerfacecolor=cmap(norm(i)), markersize=8)
                    for i in unique_labels
                ]
                num_cols = 4 if n_classes > 30 else (2 if n_classes > 10 else 1)
                plt.legend(handles=legend_elements, loc='upper left',
                           bbox_to_anchor=(1.02, 1.0),
                           title="Beam class", ncol=num_cols)
                plt.title("t-SNE Clustering: Best Beam",
                          fontsize=14, fontweight='bold')

            plt.xlabel("t-SNE Dim 1"); plt.ylabel("t-SNE Dim 2")
            plt.grid(True, linestyle='--', alpha=0.3)

        else:
            plt.scatter(Z[:, 0], Z[:, 1], s=10, alpha=0.5, color='gray')
            plt.xlabel("t-SNE Dim 1"); plt.ylabel("t-SNE Dim 2")

    plt.title(f"{label or 'Embedding Space'} ({method.upper()})", fontsize=16, fontweight='bold')
    plt.xlabel(f"{method.upper()} 1")
    plt.ylabel(f"{method.upper()} 2")
    plt.grid(True, linestyle='--', alpha=0.3)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        # bbox_inches='tight' is critical here so the wide legend doesn't get cropped
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"✅ Plot saved to: {save_path}")
        
    plt.show()

def embedding_space_visual(
    model,
    data,
    # --- ADD GRID DIM PARAMETERS ---
    grid_dim: Tuple[int, int], # Expect a tuple (N_ant_patches, N_sub_patches)
    # --- END ADD ---
    input_type="cls_emb",
    device="cpu",
    batch_size=64,
    task=None,
    visualization=False,
    labels=None,
    visualization_method="tsne",
    selected_tokens=0,
    save_filename="embedding_tsne.png"
):
    """
    Extracts embeddings... (rest of docstring)
    Args:
        ...
        grid_dim (Tuple[int, int]): The (N_ant_patches, N_sub_patches) grid dimensions for this data.
        ...
    """
    print("\nPreparing for LWM inference and embedding space visualization ...")

    # --- Get grid dims ---
    N_ant_batch, N_sub_batch = grid_dim
    # ---

    if input_type == "raw":
        output_total = data
    else:
        # We need to handle the grid dimensions in the DataLoader if batching
        # For simplicity here, assume data is small enough or modify loader if needed
        # Let's process the whole data tensor at once if possible for visualization

        model.eval()
        with torch.no_grad():
            # --- Pass grid dims to model ---
            # Ensure data is on the correct device
            data = data.to(device)
            output = model(data, N_ant_batch=N_ant_batch, N_sub_batch=N_sub_batch)
            # --- END Pass grid dims ---

            # --- Process output based on input_type ---
            if input_type == "cls_emb":
                embeddings = output[:, [0]] # Keep dim for consistency
            elif input_type == "channel_emb":
                embeddings = output # Assuming model doesn't output CLS in fine-tuning mode
            elif input_type == "combined":
                embeddings = output
            elif input_type == "mean_pooled":
                embeddings = torch.mean(output, dim=1, keepdim=True)
            elif input_type == "arbitrary_concat":
                embeddings = output[:, selected_tokens]
            elif input_type == "arbitrary_meanPooled":
                embeddings = torch.mean(output[:, selected_tokens], dim=1, keepdim=True)
            else:
                # Fallback or error for unrecognized input_type
                embeddings = output

        output_total = embeddings.float().cpu() # Move to CPU after processing

    if visualization:
        # ... (rest of your visualization code remains the same) ...
        os.makedirs("results", exist_ok=True)
        full_save_path = os.path.join("results", save_filename)
        
        visualize_embeddings(
            output_total.view(output_total.size(0), -1),
            labels=labels,
            method=visualization_method,
            label=f"Task: {task}",
            save_path=full_save_path # Pass the combined path
        )

    return output_total # Return CPU tensor

def plot_radar_chart(task_names, optimized_scores, baseline_scores, title="Task Performance Comparison", figsize=(8, 8), save_path="submission/chart.png"):
    """
    Plot a dark-themed radar chart comparing optimized and baseline scores.

    Args:
        task_names (list): List of task names (e.g., ["LoS/NLoS Classification", ...]).
        optimized_scores (list): List of optimized performance scores.
        baseline_scores (list): List of baseline performance scores.
        title (str): Title of the chart (default: "Task Performance Comparison").
        figsize (tuple): Figure size (width, height) in inches (default: (8, 8)).
        save_path (str): Path to save the figure (default: "submission/chart.png").

    Raises:
        ValueError: If input lists have mismatched lengths or are empty.
    """
    # Input validation
    if not task_names or not optimized_scores or not baseline_scores:
        raise ValueError("All input lists (task_names, optimized_scores, baseline_scores) must not be empty")
    if not (len(task_names) == len(optimized_scores) == len(baseline_scores)):
        raise ValueError("All input lists must have the same length")

    # Number of variables (tasks)
    num_tasks = len(task_names)

    # Repeat the first score to close the radar chart
    angles = [n / float(num_tasks) * 2 * pi for n in range(num_tasks)]
    angles += angles[:1]
    optimized = optimized_scores + optimized_scores[:1]
    baseline = baseline_scores + baseline_scores[:1]

    # Figure & Axes Setup
    plt.style.use('default')  # Reset to default style to avoid global dark background
    fig, ax = plt.subplots(
        figsize=figsize, dpi=300,
        subplot_kw=dict(polar=True)
    )
    fig.patch.set_facecolor('#1a1a1a')  # Dark gray background for the figure (outside the circle)
    ax.set_facecolor('#1a1a1a')  # Dark background for the plot (inside the circle)
    ax.patch.set_alpha(1)

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    # Grid & Labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(task_names, fontsize=14, fontweight='bold', color='white')
    ax.set_rlabel_position(0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=11, color='#bbbbbb')
    ax.set_ylim(0, 1.15)
    ax.grid(color='#bbbbbb', linestyle=':', linewidth=0.8)

    # Glow Effect Function
    def plot_with_glow(x, y, color, label):
        for lw, alpha in zip([15, 10, 6, 3], [0.02, 0.04, 0.06, 0.08]):
            ax.plot(x, y, linewidth=lw, color=color, alpha=alpha, zorder=1)
        ax.plot(x, y, linewidth=2.5, color=color, label=label, zorder=2)
        ax.scatter(x, y, s=100, color=color, edgecolors='white', linewidth=1.5, zorder=3)

    # Plot optimized & baseline
    plot_with_glow(angles, optimized, color='#00ffff', label='Optimized')
    plot_with_glow(angles, baseline, color='#ff5588', label='Baseline')

    # Layered Fill
    ax.fill_between(angles, optimized, color='#00ffff', alpha=0.12, zorder=1)
    ax.fill_between(angles, baseline, color='#ff5588', alpha=0.12, zorder=1)

    # Custom Legend
    legend_elements = [
        plt.Line2D([0], [0], color='#00ffff', lw=3, label='Optimized'),
        plt.Line2D([0], [0], color='#ff5588', lw=3, label='Baseline')
    ]
    ax.legend(
        handles=legend_elements,
        loc='upper right', bbox_to_anchor=(1.15, 1.15),
        frameon=True, facecolor='#bbbbbb', edgecolor='#555555', fontsize=18
    )
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=False)
    plt.show()

def plot_accuracy_tiers(embeddings, logits, labels, method="umap", save_path="results/accuracy_tiers.png"):
    """
    Reduces embeddings to 2D and colors them strictly by Top-1 and Top-3 accuracy.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import os

    # 1. Convert everything to numpy arrays
    if hasattr(embeddings, 'cpu'): embeddings = embeddings.cpu().numpy()
    if hasattr(logits, 'cpu'): logits = logits.cpu().numpy()
    if hasattr(labels, 'cpu'): labels = labels.cpu().numpy()

    labels = labels.flatten()
    
    # 2. Calculate the Accuracy Tiers
    # Sort the logits to find the top 3 predictions for each sample
    top3_preds = np.argsort(logits, axis=1)[:, -3:][:, ::-1] 
    top1_preds = top3_preds[:, 0]
    
    # Initialize an array of 2s (Defaulting to 'Incorrect')
    tiers = np.full(labels.shape, 2) 
    
    for i in range(len(labels)):
        true_label = labels[i]
        if true_label == top1_preds[i]:
            tiers[i] = 0  # Top-1 Correct
        elif true_label in top3_preds[i]:
            tiers[i] = 1  # Top-3 Correct (but Top-1 was wrong)
            
    # 3. Dimensionality Reduction
    print(f"\nRunning {method.upper()} reduction for Accuracy Tier plot...")
    if method.lower() == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=16, metric="cosine")
        except ImportError:
            raise ImportError("Please `pip install umap-learn`.")
    elif method.lower() == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42, init="pca", metric="cosine", perplexity=50)
    else:
        raise ValueError("Method must be 'tsne' or 'umap'.")
        
    Z = reducer.fit_transform(embeddings)

    # 4. Plotting
    plt.figure(figsize=(10, 8), dpi=300)
    
    # Define high-contrast colors for the tiers
    colors = {
        0: '#2ca02c', # Green: Top-1 Correct
        1: '#ff7f0e', # Orange: Top-3 Correct (Near Miss)
        2: '#d62728'  # Red: Incorrect
    }
    
    # Plot tier 0 (Green) first, then tier 1 (Orange), then tier 2 (Red) on top
    # This ensures your errors aren't buried under a sea of green dots
    for tier_val in [0, 1, 2]:
        mask = (tiers == tier_val)
        plt.scatter(Z[mask, 0], Z[mask, 1], c=colors[tier_val], s=25, alpha=0.8, edgecolors='none')

    # Custom Clean Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[0], markersize=10, label='Top-1 Correct'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[1], markersize=10, label='Top-3 Correct'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[2], markersize=10, label='Incorrect (Not in Top-3)')
    ]
    
    plt.legend(handles=legend_elements, loc='best', title="Model Accuracy", fontsize=11)
    plt.title(f"Embedding Geometry by Accuracy Tier ({method.upper()})", fontsize=15, fontweight='bold')
    
    # Darken the background slightly to make the colors pop
    ax = plt.gca()
    ax.set_facecolor('#f8f9fa')
    plt.grid(True, linestyle='--', alpha=0.5, color='white')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"✅ Accuracy Tier plot saved to: {save_path}")
        
    plt.show()
    
