import torch
import torch.nn as nn


class OmicEncoder(nn.Module):
    """
    Encoder for each omic
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return x


class LateFusionModel(nn.Module):
    """
    Fusion model, allows nn to run with selected omic
    """

    def __init__(
        self,
        input_dim: int = 2000,
        encoder_hidden_dim: int = 512,
        encoder_out_dim: int = 128,
        fusion_hidden_dim: int = 256,
        num_classes: int = 2,
        use_rna: bool = True,
        use_meth: bool = True,
        use_cnv: bool = True,
    ) -> None:
        super().__init__()
        self.use_rna = use_rna
        self.use_meth = use_meth
        self.use_cnv = use_cnv

        if not any([self.use_rna, self.use_meth, self.use_cnv]):
            raise ValueError("At least one modality must be enabled.")

        self.rna_encoder = OmicEncoder(input_dim, encoder_hidden_dim, encoder_out_dim)
        self.meth_encoder = OmicEncoder(input_dim, encoder_hidden_dim, encoder_out_dim)
        self.cnv_encoder = OmicEncoder(input_dim, encoder_hidden_dim, encoder_out_dim)

        fusion_dim = encoder_out_dim * sum([self.use_rna, self.use_meth, self.use_cnv])
        self.fusion_fc1 = nn.Linear(fusion_dim, fusion_hidden_dim)
        self.fusion_fc2 = nn.Linear(fusion_hidden_dim, num_classes)

        self.relu = nn.ReLU()

    def forward(
        self, x_rna: torch.Tensor, x_meth: torch.Tensor, x_cnv: torch.Tensor
    ) -> torch.Tensor:
        embeddings = []

        if self.use_rna:
            z_rna = self.rna_encoder(x_rna)
            embeddings.append(z_rna)

        if self.use_meth:
            z_meth = self.meth_encoder(x_meth)
            embeddings.append(z_meth)

        if self.use_cnv:
            z_cnv = self.cnv_encoder(x_cnv)
            embeddings.append(z_cnv)

        fused = torch.cat(embeddings, dim=1)
        out = self.relu(self.fusion_fc1(fused))
        out = self.fusion_fc2(out)
        return out
