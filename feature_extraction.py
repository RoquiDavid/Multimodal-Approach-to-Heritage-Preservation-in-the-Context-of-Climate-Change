import os
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pillow_heif import register_heif_opener
from torchvision import transforms
from transformers import ViTModel, ViTImageProcessor


#Path to the file
file_path = '/Data/matrice_NDS.xlsx'

sheet_name = "i_0"

df = pd.read_excel(file_path, sheet_name=sheet_name, header=3)

df = df.iloc[2:]

df.reset_index(drop=True, inplace=True)

rename_dict = {
    "Unnamed: 24": "sel_secondaires_1",
    "Unnamed: 25": "sel_secondaires_2",
    "Sels": "sel_principaux",
    "Unnamed: 27":"i_0 général_test"
}
df.rename(columns=rename_dict, inplace=True)
df = df.drop(columns=["Unnamed: 26", "i structure","Commentaire (traiter en audio)","i(diag)","% H2O 0-1cm"])
label = df["Aspect général"]
df

#Text to boolean convertion
df_one_hot = pd.get_dummies(df, columns=['Matériau','Partie sculptée','Commentaire structure','sel_secondaires_1','sel_secondaires_2','sel_principaux','Zone'])
df_one_hot

#Remove string
df_one_hot["Lmoy"] = df_one_hot["Lmoy"].replace("Pas fait", np.nan)
df_one_hot["Amoy"] = df_one_hot["Amoy"].replace("Pas", np.nan)
df_one_hot["Bmoy"] = df_one_hot["Bmoy"].replace("Pas", np.nan)


#Register HEIC support for Pillow lib
register_heif_opener()

def get_images_from_heic_subfolders(directory_path, output_format="jpeg"):
    image_paths = []
    subfolders = sorted(os.listdir(directory_path))  # Trier pour garantir l'ordre
    for subfolder in subfolders:
        subfolder_path = os.path.join(directory_path, subfolder)
        if os.path.isdir(subfolder_path):  # Vérifier si c'est un sous-dossier
            # Rechercher les fichiers HEIC
            files = [f for f in os.listdir(subfolder_path) if f.lower().endswith('.heic')]
            if files:  # Si des fichiers HEIC sont trouvés
                for file in files:  # Traiter chaque fichier
                    heic_path = os.path.join(subfolder_path, file)
                    # Charger l'image HEIC
                    image = Image.open(heic_path)
                    # Convertir au format souhaité (JPEG ou PNG)
                    converted_path = heic_path.replace(".heic", f".{output_format}")
                    image.save(converted_path, format=output_format.upper())  # Utiliser 'JPEG' pour JPG
                    image_paths.append(converted_path)
            else:
                print(f"Aucun fichier HEIC trouvé dans {subfolder_path}.")
    return image_paths

#Define directory
dir1 = 'Data/Photos_SO_blocparbloc_1a33'
dir2 = 'Data/Photos_NE_blocparbloc_34a70'

#Convert HEIC to jpeg
image_paths1 = get_images_from_heic_subfolders(dir1, output_format="jpeg")
image_paths2 = get_images_from_heic_subfolders(dir2, output_format="jpeg")




folders = [
    "/content/drive/MyDrive/Thèse/Dataset/Photos_SO_blocparbloc_1a33_converted",
    "/content/drive/MyDrive/Thèse/Dataset/Photos_NE_blocparbloc_34a70_converted",
]


#Feature extraction by VisuaTransformer
model_name = "google/vit-base-patch16-224-in21k"
model = ViTModel.from_pretrained(model_name)
processor = ViTImageProcessor.from_pretrained(model_name)
model.eval()  #Evaluation mod
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

#Image folder
folders = [
    "/content/drive/MyDrive/Thèse/Dataset/Photos_SO_blocparbloc_1a33_converted",
    "/content/drive/MyDrive/Thèse/Dataset/Photos_NE_blocparbloc_34a70_converted",
]

#Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),  #Resize to fit the model
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),  # Normalisation
])

#Function to extract image features
def extract_features(image_path, model):
    image = Image.open(image_path).convert("RGB")  #Open in rgb mode
    image_tensor = transform(image).unsqueeze(0).to(device)  #Transform and add bath dimension
    with torch.no_grad():
        outputs = model(image_tensor)  #Feature extraction
        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()  #Mean on batch
    return embeddings.cpu().numpy()  #Convert to numpy

#Function to extract the characters between the first and second underscore of the folder
def extract_between_underscores_from_folder(folder_path):
    match = re.search(r"_(.*?)_", folder_path)  # Recherche entre deux underscores
    return match.group(1) if match else None  # Retourne la valeur trouvée ou None

feature_list = []

for folder in folders:
    folder_tag = extract_between_underscores_from_folder(folder)  
    for file_name in os.listdir(folder):
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg')): 
            image_path = os.path.join(folder, file_name)
            feature_vector = extract_features(image_path, model)
            feature_list.append({
                "image_name": file_name,
                "orientation": folder_tag,  
                **{f"feature_{i}": val for i, val in enumerate(feature_vector)}
            })
            print(f"Extracted features for {file_name} from folder {folder_tag}")


df_features = pd.DataFrame(feature_list)

#Save to csv
df_features.to_csv("image_features_with_folder_tags.csv", index=False)
print("Features saved to 'image_features_with_folder_tags.csv'")


#Extract numbers after underscore
def extract_numbers(name):
    return list(map(int, re.findall(r'\d+', name)))

#Add temp column numbers to sort
df_features["numbers"] = df_features["image_name"].apply(extract_numbers)

#Sort by the extracted numbers, converting the lists into tuples for lexicographic sorting
df_features = df_features.sort_values(by="numbers", key=lambda col: col.map(tuple))

#Remove number column after the sort
df_features = df_features.drop(columns=["numbers"])


#Numerical convertion  1= SO et 0 = NE etc...
df_features["orientation"] = pd.Categorical(df_features["orientation"]).codes


#Function to extract the common prefix and keep only the first number
def extract_id(name):
    # Extraire le premier nombre dans le nom
    match = re.search(r"_(\d+)", name)
    return int(match.group(1)) if match else None

#ID extract image id
df_features["ID"] = df_features["image_name"].apply(extract_id)

#Sort ID by features
aggregation_functions = {col: "mean" for col in df_features.columns if col.startswith("feature_")}
df_grouped = df_features.groupby("ID").agg(aggregation_functions).reset_index()

#Grouped by and and take orientation as reference value
df_grouped["orientation"] = df_features.groupby("ID")["orientation"].first().values


#Sort by id
df_grouped = df_grouped.sort_values(by="ID")


#output folder
output_folder = "/"

#Save sensor dataset
df_one_hot.to_csv(f"{output_folder}df_sensors.csv", index=False)

#Save image dataset
df_grouped.to_csv(f"{output_folder}df_images.csv", index=False)

