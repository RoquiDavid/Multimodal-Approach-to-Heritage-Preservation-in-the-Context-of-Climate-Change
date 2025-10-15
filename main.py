# main.py

#Imports
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score)

# Local imports
from config import COMMON_CONFIG, SEEDS
from data_utils import extract_numeric_id, pad_missing_data, AggressiveAugmentation
from models import (TinyTransformer, TinyVisualBERT, TinyPerceiver, TinyPerceiverIO,
                    OurApproachTiny, TinySensorOnly, TinyImageOnly)
from training import train_tiny_model, collect_predictions
from reporting import (plot_correlation_study_results, plot_results_tiny,
                       print_results_summary_tiny)


#Benchmark function
def run_complete_benchmark_tiny(train_loader_aug, val_loader, test_loader, sensor_dim, img_dim, best_target_correlation=0.5):
    print(f"\nBenchmark with following correlations: {best_target_correlation}")
    print("\n" + "="*100)

    print(f"\nConfiguration")
    print(f"  Latent dim: {COMMON_CONFIG['latent_dim']}")
    print(f"  Num latents: {COMMON_CONFIG['num_latents']}")
    print(f"  Dropout: {COMMON_CONFIG['dropout']}")

    input_dim = sensor_dim + img_dim

    print("\n" + "="*100)
    print("Multimodal baseline")
    print("="*100)

    models_config = {
        'Transformer': {
            'builder': lambda: TinyTransformer(input_dim, hidden_dim=COMMON_CONFIG['hidden_dim'],
                                              dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        },
        'VisualBERT': {
            'builder': lambda: TinyVisualBERT(input_dim, hidden_size=COMMON_CONFIG['hidden_dim'],
                                             dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        },
        'Perceiver': {
            'builder': lambda: TinyPerceiver(input_dim, d_latents=COMMON_CONFIG['latent_dim'],
                                            num_latents=COMMON_CONFIG['num_latents'],
                                            dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        },
        'PerceiverIO_Classic': {
            'builder': lambda: TinyPerceiverIO(sensor_dim, img_dim,
                                              latent_dim=COMMON_CONFIG['latent_dim'],
                                              num_latents=COMMON_CONFIG['num_latents'],
                                              dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        },
        'Our_Approach': {
            'builder': lambda: OurApproachTiny(sensor_dim, img_dim,
                                              latent_dim=COMMON_CONFIG['latent_dim'],
                                              num_latents=COMMON_CONFIG['num_latents'],
                                              dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': True,
            'target_correlation': best_target_correlation
        }
    }

    multimodal_results = {}

    for model_name, config in models_config.items():
        print(f"\n{'='*80}")
        print(f"Model:  {model_name}")
        print(f"{'='*80}")

        all_val_logits, all_test_logits = [], []

        for seed in SEEDS:
            print(f"Seed {seed}...")
            model = config['builder']()
            tc = config.get('target_correlation', 0.5)
            model = train_tiny_model(model, train_loader_aug, val_loader, seed,
                                   is_adaptive=config['is_adaptive'],
                                   target_correlation=tc)
            vl, vlab, tl, tlab = collect_predictions(model, val_loader, test_loader)
            all_val_logits.append(torch.softmax(vl, dim=1))
            all_test_logits.append(torch.softmax(tl, dim=1))

        val_labels = vlab.numpy()
        test_labels = tlab.numpy()
        val_preds = [vl.argmax(dim=1).numpy() for vl in all_val_logits]
        val_accs = [accuracy_score(val_labels, vp) for vp in val_preds]
        weights = np.array(val_accs) / np.sum(val_accs)
        ens_probs = sum(w * tl for w, tl in zip(weights, all_test_logits))
        ens_preds = ens_probs.argmax(dim=1).numpy()

        acc = accuracy_score(test_labels, ens_preds)
        f1 = f1_score(test_labels, ens_preds, average='weighted', zero_division=0)
        prec = precision_score(test_labels, ens_preds, average='weighted', zero_division=0)
        rec = recall_score(test_labels, ens_preds, average='weighted', zero_division=0)

        multimodal_results[model_name] = {
            'weighted_ensemble': {
                'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec,
                'predictions': ens_preds, 'probabilities': ens_probs.numpy()
            },
            'test_labels': test_labels
        }

        print(f"Accuracy: {acc:.4f}, F1: {f1:.4f}")

    print("\n" + "="*100)
    print("Unimodal ablations")
    print("="*100)

    unimodal_configs = {
        'SensorOnly': {
            'builder': lambda: TinySensorOnly(sensor_dim, hidden_dim=COMMON_CONFIG['hidden_dim'],
                                             dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        },
        'ImageOnly': {
            'builder': lambda: TinyImageOnly(img_dim, hidden_dim=COMMON_CONFIG['hidden_dim'],
                                            dropout=COMMON_CONFIG['dropout']),
            'is_adaptive': False
        }
    }

    ablation_results = {}

    for model_name, config in unimodal_configs.items():
        print(f"\n{'='*80}")
        print(f"{model_name}")
        print(f"{'='*80}")

        all_val_logits, all_test_logits = [], []

        for seed in SEEDS:
            print(f"Seed {seed}...")
            model = config['builder']()
            model = train_tiny_model(model, train_loader_aug, val_loader, seed,
                                   is_adaptive=config['is_adaptive'], epochs=30)
            vl, vlab, tl, tlab = collect_predictions(model, val_loader, test_loader)
            all_val_logits.append(torch.softmax(vl, dim=1))
            all_test_logits.append(torch.softmax(tl, dim=1))

        val_labels = vlab.numpy()
        test_labels = tlab.numpy()
        val_preds = [vl.argmax(dim=1).numpy() for vl in all_val_logits]
        val_accs = [accuracy_score(val_labels, vp) for vp in val_preds]
        weights = np.array(val_accs) / np.sum(val_accs)
        ens_probs = sum(w * tl for w, tl in zip(weights, all_test_logits))
        ens_preds = ens_probs.argmax(dim=1).numpy()

        acc = accuracy_score(test_labels, ens_preds)
        f1 = f1_score(test_labels, ens_preds, average='weighted', zero_division=0)
        acc_std = np.std(val_accs)
        acc_ci = 1.96 * acc_std / np.sqrt(len(val_accs))

        ablation_results[model_name] = {
            'accuracy': acc,
            'accuracy_ci': acc_ci,
            'f1': f1,
            'predictions': ens_preds,
            'test_labels': test_labels
        }

        print(f"Accuracy: {acc:.4f}±{acc_ci:.4f}, F1: {f1:.4f}")

    return multimodal_results, ablation_results

#Hyper parameters study
def run_correlation_study(train_loader_aug, val_loader, test_loader, sensor_dim, img_dim):
    print("\n" + "="*100)
    print("Hyper parameter study - correlation")
    print("="*100)

    correlations_to_test = [0.1, 0.3, 0.5, 0.7, 0.9]
    study_results = {}

    for tc in correlations_to_test:
        print(f"\n{'='*80}\n Correlation test = {tc}\n{'='*80}")

        all_val_logits, all_test_logits = [], []

        for seed in SEEDS:
            print(f"Seed {seed}...")
            model = OurApproachTiny(sensor_dim, img_dim,
                                    latent_dim=COMMON_CONFIG['latent_dim'],
                                    num_latents=COMMON_CONFIG['num_latents'],
                                    dropout=COMMON_CONFIG['dropout'])

            # Train with the actual correlation
            model = train_tiny_model(model, train_loader_aug, val_loader, seed,
                                   is_adaptive=True, target_correlation=tc)

            vl, vlab, tl, tlab = collect_predictions(model, val_loader, test_loader)
            all_val_logits.append(torch.softmax(vl, dim=1))
            all_test_logits.append(torch.softmax(tl, dim=1))

        # Metrics
        val_labels = vlab.numpy()
        test_labels = tlab.numpy()
        val_preds = [vl.argmax(dim=1).numpy() for vl in all_val_logits]
        val_accs = [accuracy_score(val_labels, vp) for vp in val_preds]
        weights = np.array(val_accs) / np.sum(val_accs)
        ens_probs = sum(w * tl for w, tl in zip(weights, all_test_logits))
        ens_preds = ens_probs.argmax(dim=1).numpy()

        acc = accuracy_score(test_labels, ens_preds)
        f1 = f1_score(test_labels, ens_preds, average='weighted', zero_division=0)

        study_results[tc] = {'accuracy': acc, 'f1': f1}
        print(f"For tc={tc} -> Accuracy: {acc:.4f}, F1: {f1:.4f}")

    return study_results

#Experiment function
def run_complete_experiment_tiny(train_s, train_i, train_y, val_loader, test_loader):
    print("\n" + "="*100)
    print("Benchmark:")
    print("="*100)
    print("\n Data")
    print(f"  Train: {len(train_y)} samples (→ {len(train_y)*15} with augmentation)")
    print(f"  Val:   {len(val_loader.dataset)} samples")
    print(f"  Test:  {len(test_loader.dataset)} samples")
    print(f"  Sensor dim: {train_s.shape[1]}")
    print(f"  Image dim:  {train_i.shape[1]}")

    print("\n Common configuration")
    for key, value in COMMON_CONFIG.items():
        print(f"  {key}: {value}")

    print("\n Models:")
    print("  - Transformer")
    print("  - VisualBERT")
    print("  - Perceiver")
    print("  - PerceiverIO Classic ")
    print("  - Our_Approach (transformers.PerceiverModel + Adaptive Barlow Twins)")

    # Data loader with data augmentation
    train_aug = AggressiveAugmentation(train_s, train_i, train_y, multiplier=15)
    train_loader_aug = DataLoader(train_aug, batch_size=8, shuffle=True)

    #Launch target correlation study
    correlation_study_results = run_correlation_study(
        train_loader_aug, val_loader, test_loader,
        train_s.shape[1], train_i.shape[1]
    )

    #Visualize
    best_target_correlation = plot_correlation_study_results(correlation_study_results)
    print(f"\n Best value for 'target_correlation' : {best_target_correlation}")

    #Launch the benchmark with the best target correlation
    multimodal_results, ablation_results = run_complete_benchmark_tiny(
        train_loader_aug, val_loader, test_loader,
        train_s.shape[1], train_i.shape[1],
        best_target_correlation=best_target_correlation
    )

    # Visualisations
    print("\n" + "="*100)
    print("Visualisation")
    print("="*100)
    plot_results_tiny(multimodal_results, ablation_results)

    # Résultats
    print("\n" + "="*100)
    print("Final results:")
    print("="*100)
    print_results_summary_tiny(multimodal_results, ablation_results)


    #Final sum up
    best_model = max(multimodal_results.items(),
                    key=lambda x: x[1]['weighted_ensemble']['accuracy'])

    print("\n" + "="*100)
    print("Benchmark results:")
    print("="*100)

    print(f"Best model: {best_model[0]}")
    print(f"Accuracy: {best_model[1]['weighted_ensemble']['accuracy']:.4f}")
    print(f"F1-Score: {best_model[1]['weighted_ensemble']['f1']:.4f}")


    return multimodal_results, ablation_results




if __name__ == '__main__':
    # NOTE: Update these paths to point to your actual CSV files
    sensor_path = "data/df_sensors.csv"
    image_path = "data/df_images.csv"

    sensor = pd.read_csv(sensor_path)
    image = pd.read_csv(image_path)

    #Replace ID column with the correct numerical ID
    sensor["ID"] = sensor["ID"].apply(extract_numeric_id)

    #Get id to remove data (with no label)
    ids_to_drop = sensor.loc[sensor["Aspect général"].isna(), "ID"].tolist()

    #Remove id with no labels
    df_main_cleaned = sensor.dropna(subset=["Aspect général"])

    #Print ID dropped
    print("IDs à supprimer :", ids_to_drop)
    print("\nDataset principal après suppression :")
    sensor = df_main_cleaned
    image = image[~image["ID"].isin(ids_to_drop)]

    df_image = image[(image["ID"] >= 0) & (image["ID"] <= 70)]
    df_sensor = sensor[(sensor["ID"] >= 0) & (sensor["ID"] <= 70)]

    label = df_sensor["Aspect général"]
    df_sensor = df_sensor.drop(columns=["ID", "Aspect général"])

    sensor_features = torch.tensor(df_sensor.fillna(0).astype(float).to_numpy(), dtype=torch.float32)
    image_features = torch.tensor(df_image.fillna(0).astype(float).to_numpy(), dtype=torch.float32)
    labels = torch.tensor(label.fillna(0).astype(float).to_numpy(), dtype=torch.float32)

    sensor_tensor, image_tensor, labels_tensor = pad_missing_data(sensor_features, image_features, labels)

    #Normalization
    sensor_tensor = sensor_tensor.float()
    labels_tensor = labels_tensor.long()
    image_tensor  = image_tensor.float()

    #Sliding window
    window_size, stride = 5, 1

    #Sensors
    sensor_windows = sensor_tensor.unfold(0, window_size, stride)
    num_windows    = sensor_windows.size(0)
    sensor_windows = sensor_windows.reshape(num_windows, -1)
    target_image  = image_tensor[window_size-1:]
    target_labels = labels_tensor[window_size-1:]

    # 4. Triple stratified split  train / val / test
    labels_np = target_labels.cpu().numpy()
    counts    = np.bincount(labels_np)
    strat_all = labels_np if np.min(counts) >= 2 else None

    if strat_all is None:
        print("Attention : classes rares détectées → split non-stratifié train/val/test.")

    indices   = np.arange(len(target_labels))
    # 4.1 Train vs (Val+Test)
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.4,
        stratify=strat_all,
        random_state=42
    )
    # 4.2 (Val+Test) → Val / Test
    strat_temp = labels_np[temp_idx] if strat_all is not None else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        stratify=strat_temp,
        random_state=42
    )

    #Dataset creation
    train_s, train_i, train_y = sensor_windows[train_idx], target_image[train_idx], target_labels[train_idx]
    val_s,   val_i,   val_y   = sensor_windows[val_idx],   target_image[val_idx],   target_labels[val_idx]
    test_s,  test_i,  test_y  = sensor_windows[test_idx],  target_image[test_idx],  target_labels[test_idx]

    #Loader
    class_counts   = torch.bincount(train_y)
    class_weights  = 1.0 / (class_counts.float() + 1e-8)
    sample_weights = class_weights[train_y]
    sampler        = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(train_s, train_i, train_y),
                              batch_size=32, sampler=sampler)
    val_loader   = DataLoader(TensorDataset(val_s,   val_i,   val_y),
                              batch_size=32, shuffle=False)
    test_loader  = DataLoader(TensorDataset(test_s,  test_i,  test_y),
                              batch_size=32, shuffle=False)

    #Data verification
    print("Shape of sensor_features:", sensor_features.shape)
    print("Shape of image_features:", image_features.shape)
    print("Shape of labels:", labels.shape)

    multimodal_results, ablation_results = run_complete_experiment_tiny(
        train_s,
        train_i,
        train_y,
        val_loader,
        test_loader
    )
 
