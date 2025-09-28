# model.py

import torch
import torch.nn as nn
from layers import EnhancedHypergraphConv


class MLP_Enhanced_ATDHGN(nn.Module):
    def __init__(self, num_nodes, T0_edges, T0_weights, seq_len, pred_len,
                 periodicity_features,
                 in_dim=1, embed_dim=64, hid_dim=128,
                 time_embed_dim=16, period_embed_dim=16,
                 num_times_of_day=288, num_days_of_week=7):
        super(MLP_Enhanced_ATDHGN, self).__init__()
        self.num_nodes = num_nodes
        self.pred_len = pred_len
        self.T0_edges = T0_edges

        self.register_buffer('T0_weights', T0_weights.clone())
        self.T_weights = nn.Parameter(T0_weights.clone())
        self.register_buffer('periodicity_features', periodicity_features)

        # Feature embeddings
        self.time_of_day_embedding = nn.Embedding(num_times_of_day, time_embed_dim)
        self.day_of_week_embedding = nn.Embedding(num_days_of_week, time_embed_dim)
        self.periodicity_embedding = nn.Linear(2, period_embed_dim)

        # Model components
        total_in_dim = in_dim + 2 * time_embed_dim + period_embed_dim
        self.start_conv = nn.Conv2d(in_channels=total_in_dim, out_channels=embed_dim, kernel_size=(1, 1))

        self.node_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim)
        )

        self.feature_proj = nn.Linear(embed_dim, hid_dim)
        self.hgc = EnhancedHypergraphConv(hid_dim, hid_dim, T_edges=self.T0_edges, num_nodes=self.num_nodes)
        self.gru = nn.GRU(hid_dim, hid_dim, batch_first=True)

        self.temporal_mlp = nn.Sequential(
            nn.Linear(seq_len * hid_dim, hid_dim * 2),
            nn.ReLU(),
            nn.Linear(hid_dim * 2, hid_dim)
        )

        self.fusion_norm = nn.LayerNorm(hid_dim)

        self.output_proj = nn.Sequential(
            nn.Linear(hid_dim, hid_dim * 2),
            nn.ReLU(),
            nn.Linear(hid_dim * 2, pred_len)
        )

    def forward(self, x_seq, time_features):
        batch_size, seq_len, _, _ = x_seq.shape

        # 1. Embed external features
        tod_embed = self.time_of_day_embedding(time_features[..., 1])
        dow_embed = self.day_of_week_embedding(time_features[..., 0])
        time_embed = torch.cat([dow_embed, tod_embed], dim=-1)
        time_embed_expanded = time_embed.unsqueeze(2).expand(-1, -1, self.num_nodes, -1)

        period_feat = self.periodicity_features.view(1, 1, self.num_nodes, 2).expand(batch_size, seq_len, -1, -1)
        period_embed = self.periodicity_embedding(period_feat)

        # 2. Combine features and project
        x_with_features = torch.cat([x_seq, time_embed_expanded, period_embed], dim=-1)
        x_embed = self.start_conv(x_with_features.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        x_enhanced_embed = self.node_mlp(x_embed)
        x_proj = self.feature_proj(x_enhanced_embed)

        # 3. Spatial feature extraction (Hypergraph Conv)
        x_hgc_input = x_proj.reshape(batch_size * seq_len, self.num_nodes, -1)
        hgc_out = self.hgc(x_hgc_input, self.T_weights)
        gru_inputs = hgc_out.view(batch_size, seq_len, self.num_nodes, -1)

        # 4. Temporal feature extraction (GRU and MLP)
        gru_inputs_reshaped = gru_inputs.permute(0, 2, 1, 3).reshape(batch_size * self.num_nodes, seq_len, -1)
        _, gru_summary = self.gru(gru_inputs_reshaped)
        gru_summary = gru_summary.squeeze(0).reshape(batch_size, self.num_nodes, -1)

        temporal_mlp_input = gru_inputs.permute(0, 2, 1, 3).reshape(batch_size, self.num_nodes, -1)
        mlp_summary = self.temporal_mlp(temporal_mlp_input)

        # 5. Fusion and Output
        final_hidden = self.fusion_norm(gru_summary + mlp_summary)
        output = self.output_proj(final_hidden)

        return output.permute(0, 2, 1).unsqueeze(-1)