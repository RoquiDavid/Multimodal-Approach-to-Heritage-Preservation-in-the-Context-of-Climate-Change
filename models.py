# models.py

import torch
import torch.nn as nn
from transformers import PerceiverModel, PerceiverConfig, VisualBertModel, VisualBertConfig
from config import device

#Baseline models. All models are adapted for small dataset
class TinyTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_heads=2, dropout=0.4, num_classes=5):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        #One encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, s, i):
        x = torch.cat([s, i], dim=1).unsqueeze(1)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.classifier(x)

class TinyVisualBERT(nn.Module):
    def __init__(self, input_dim, hidden_size=64, dropout=0.4, num_classes=5):
        super().__init__()

        #Configuration
        config = VisualBertConfig(
            hidden_size=hidden_size,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=hidden_size * 2,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout
        )

        self.input_projection = nn.Linear(input_dim, hidden_size)
        self.visualbert = VisualBertModel(config)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, s, i):
        x = torch.cat([s, i], dim=1).unsqueeze(1)
        x_proj = self.input_projection(x)
        outputs = self.visualbert(input_ids=None, inputs_embeds=x_proj)
        pooled = outputs.pooler_output if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None else outputs.last_hidden_state.mean(dim=1)
        pooled = self.layer_norm(pooled)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

class TinyPerceiver(nn.Module):
    def __init__(self, input_dim, d_latents=32, num_latents=4, dropout=0.4, num_classes=5):
        super().__init__()

        def _calculate_num_heads(model_dim, latent_dim, max_heads=8):
            """Calcule le nombre de têtes d'attention compatible"""
            for h in range(min(max_heads, model_dim, latent_dim), 0, -1):
                if model_dim % h == 0 and latent_dim % h == 0:
                    return h
            return 1

        cross_heads = _calculate_num_heads(input_dim, d_latents)

        config = PerceiverConfig(
            num_latents=num_latents,
            d_latents=d_latents,
            num_self_attention_blocks=1,
            num_cross_attention_heads=cross_heads,
            d_model=input_dim
        )

        self.perceiver = PerceiverModel(config).to(device)
        self.layer_norm = nn.LayerNorm(d_latents)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_latents, num_classes)

    def forward(self, s, i):
        x = torch.cat([s, i], dim=1).unsqueeze(1)
        out = self.perceiver(inputs=x).last_hidden_state.mean(dim=1)
        out = self.layer_norm(out)
        out = self.dropout(out)
        return self.classifier(out)

class PerceiverIODecoder(nn.Module):
    def __init__(self, latent_dim, num_classes, num_output_queries=4):
        super().__init__()
        self.output_queries = nn.Parameter(torch.randn(1, num_output_queries, latent_dim))
        self.cross_attn = nn.MultiheadAttention(embed_dim=latent_dim, num_heads=2, batch_first=True)
        self.norm = nn.LayerNorm(latent_dim)
        self.output_proj = nn.Linear(latent_dim, num_classes)

    def forward(self, latent_representation):
        if latent_representation.dim() == 2:
            latent_representation = latent_representation.unsqueeze(1)
        queries = self.output_queries.expand(latent_representation.size(0), -1, -1)
        decoded, _ = self.cross_attn(query=queries, key=latent_representation, value=latent_representation)
        return self.output_proj(self.norm(decoded).mean(dim=1))

class TinyPerceiverIO(nn.Module):
    def __init__(self, sensor_dim, img_dim, latent_dim=32, num_latents=4,
                 num_classes=5, dropout=0.4):
        super().__init__()

        def get_heads(m, l, max_h=8):
            for h in range(min(max_h, m, l), 0, -1):
                if m % h == 0 and l % h == 0:
                    return h
            return 1

        #Perceiver for sensors
        hs = get_heads(sensor_dim, latent_dim)
        cfg_s = PerceiverConfig(
            num_latents=num_latents,
            d_latents=latent_dim,
            num_self_attention_blocks=1,
            num_cross_attention_heads=hs,
            d_model=sensor_dim
        )
        self.s_perc = PerceiverModel(cfg_s).to(device)

        #Perceiver for images
        self.i_proj = nn.Sequential(
            nn.Linear(img_dim, latent_dim),
            nn.Dropout(dropout),
            nn.LayerNorm(latent_dim)
        ).to(device)

        hi = get_heads(latent_dim, latent_dim)
        cfg_i = PerceiverConfig(
            num_latents=num_latents,
            d_latents=latent_dim,
            num_self_attention_blocks=1,
            num_cross_attention_heads=hi,
            d_model=latent_dim
        )
        self.i_perc = PerceiverModel(cfg_i).to(device)

        #Fusion
        self.fusion_norm = nn.LayerNorm(latent_dim * 2)
        self.fusion_proj = nn.Linear(latent_dim * 2, latent_dim)
        self.dropout = nn.Dropout(dropout)

        #Decoder
        self.decoder = PerceiverIODecoder(latent_dim=latent_dim, num_classes=num_classes,
                                         num_output_queries=4)

    def forward(self, s, i):
        #Encoder
        sensor_latents = self.s_perc(inputs=s.unsqueeze(1)).last_hidden_state
        zs = sensor_latents.mean(dim=1)

        image_proj = self.i_proj(i)
        image_latents = self.i_perc(inputs=image_proj.unsqueeze(1)).last_hidden_state
        zi = image_latents.mean(dim=1)

        #Fusion
        fused = torch.cat([zs, zi], dim=1)
        fused = self.fusion_norm(fused)
        fused = self.dropout(fused)
        fused_latent = self.fusion_proj(fused)

        #Decoder
        logits = self.decoder(fused_latent)

        return logits, zs, zi

#Our approach
class OurApproachTiny(nn.Module):
    """
    PerceiverIO + Adaptive Barlow Twins Loss
    """
    def __init__(self, sensor_dim, img_dim, latent_dim=32, num_latents=4,
                 num_classes=5, dropout=0.4):
        super().__init__()

        def get_heads(m, l, max_h=8):
            for h in range(min(max_h, m, l), 0, -1):
                if m % h == 0 and l % h == 0:
                    return h
            return 1

        #Sensors perceiver
        hs = get_heads(sensor_dim, latent_dim)
        cfg_s = PerceiverConfig(
            num_latents=num_latents,
            d_latents=latent_dim,
            num_self_attention_blocks=1,
            num_cross_attention_heads=hs,
            d_model=sensor_dim
        )
        self.s_perc = PerceiverModel(cfg_s).to(device)

        #Image perceiver
        self.i_proj = nn.Sequential(
            nn.Linear(img_dim, latent_dim),
            nn.Dropout(dropout),
            nn.LayerNorm(latent_dim)
        ).to(device)

        hi = get_heads(latent_dim, latent_dim)
        cfg_i = PerceiverConfig(
            num_latents=num_latents,
            d_latents=latent_dim,
            num_self_attention_blocks=1,
            num_cross_attention_heads=hi,
            d_model=latent_dim
        )
        self.i_perc = PerceiverModel(cfg_i).to(device)

        #Fusion
        self.fusion_norm = nn.LayerNorm(latent_dim * 2)
        self.fusion_proj = nn.Linear(latent_dim * 2, latent_dim)
        self.dropout = nn.Dropout(dropout)

        #Decoder
        self.decoder = PerceiverIODecoder(latent_dim=latent_dim, num_classes=num_classes,
                                         num_output_queries=4)

    def forward(self, s, i):
        #Encoder
        sensor_latents = self.s_perc(inputs=s.unsqueeze(1)).last_hidden_state
        zs = sensor_latents.mean(dim=1)

        image_proj = self.i_proj(i)
        image_latents = self.i_perc(inputs=image_proj.unsqueeze(1)).last_hidden_state
        zi = image_latents.mean(dim=1)

        #Fusion
        fused = torch.cat([zs, zi], dim=1)
        fused = self.fusion_norm(fused)
        fused = self.dropout(fused)
        fused_latent = self.fusion_proj(fused)

        #Decoder
        logits = self.decoder(fused_latent)

        return logits, zs, zi

class AdaptiveMultimodalLoss(nn.Module):
    """
    Adaptive Barlow Twins Loss - VOTRE CONTRIBUTION PRINCIPALE

    Innovations:
    1. Target de corrélation partielle (0.5) pour équilibrer similarité/complémentarité
    2. Pondération alpha pour décorrélation hors-diagonale
    3. Scheduling adaptatif qui décroît avec les epochs

    Note: Lambda très faible (0.01) adapté pour petit dataset
    """
    def __init__(self, base_loss_fn, lambda_initial=0.01, alpha=0.05, target_correlation=0.5):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.lambda_initial = lambda_initial
        self.alpha = alpha
        self.target_correlation = target_correlation

    def barlow_twins_loss(self, z1, z2):
        batch_size = z1.size(0)

        #Normalisation
        z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
        z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)

        #Cross-correlation matrix
        c = torch.mm(z1_norm.T, z2_norm) / batch_size

        #Partial target (0.5)
        on_diag = torch.diagonal(c).add_(-self.target_correlation).pow_(2).sum()

        #Weighted decorrelation
        off_diag = c.flatten()[:-1].view(c.shape[0]-1, c.shape[0]+1)[:, 1:].pow_(2).sum()

        return on_diag + self.alpha * off_diag

    def forward(self, logits, labels, zs, zi, epoch):
        ce_loss = self.base_loss_fn(logits, labels)
        bt_loss = self.barlow_twins_loss(zs, zi)

        # INNOVATION 3: Scheduling adaptatif
        lambda_t = self.lambda_initial * (0.98 ** (epoch // 5))

        return ce_loss + lambda_t * bt_loss

#Unimodal models for ablation study
class TinySensorOnly(nn.Module):
    def __init__(self, sensor_dim, hidden_dim=64, dropout=0.4, num_classes=5):
        super().__init__()
        self.input_proj = nn.Linear(sensor_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=2,
                                                   dim_feedforward=hidden_dim*2,
                                                   dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, s, i=None):
        x = s.unsqueeze(1)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.classifier(x)

class TinyImageOnly(nn.Module):
    def __init__(self, img_dim, hidden_dim=64, dropout=0.4, num_classes=5):
        super().__init__()
        self.input_proj = nn.Linear(img_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=2,
                                                   dim_feedforward=hidden_dim*2,
                                                   dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, s, i):
        x = i.unsqueeze(1)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.classifier(x)
