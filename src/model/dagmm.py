import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DaGMM(nn.Module):
    def __init__(self, input_dim=360, n_gmm=2, latent_dim=3):
        super(DaGMM, self).__init__()

        enc_out_dim = max(1, latent_dim - 2)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, enc_out_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(enc_out_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, input_dim)
        )

        z_dim = enc_out_dim + 2
        self.estimation = nn.Sequential(
            nn.Linear(z_dim, 16),
            nn.Tanh(),
            nn.Dropout(p=0.5),
            nn.Linear(16, n_gmm),
            nn.Softmax(dim=1)
        )

        self.z_dim = z_dim
        self.n_gmm = n_gmm

        self.register_buffer('phi', torch.zeros(n_gmm))
        self.register_buffer('mu', torch.zeros(n_gmm, z_dim))
        self.register_buffer('cov', torch.zeros(n_gmm, z_dim, z_dim))

    def relative_euclidean_distance(self, a, b):
        return (a - b).norm(2, dim=1) / (a.norm(2, dim=1) + 1e-8)

    def forward(self, x):
        enc = self.encoder(x)
        dec = self.decoder(enc)

        rec_cosine = F.cosine_similarity(x, dec, dim=1)
        rec_euclidean = self.relative_euclidean_distance(x, dec)

        z = torch.cat([enc, rec_euclidean.unsqueeze(-1), rec_cosine.unsqueeze(-1)], dim=1)
        gamma = self.estimation(z)

        return enc, dec, z, gamma

    def compute_gmm_params(self, z, gamma):
        N = gamma.size(0)
        sum_gamma = torch.sum(gamma, dim=0)
        phi = sum_gamma / N

        mu = torch.sum(gamma.unsqueeze(-1) * z.unsqueeze(1), dim=0) / (sum_gamma.unsqueeze(-1) + 1e-8)

        z_mu = (z.unsqueeze(1) - mu.unsqueeze(0))
        z_mu_outer = z_mu.unsqueeze(-1) * z_mu.unsqueeze(-2)

        cov = torch.sum(gamma.unsqueeze(-1).unsqueeze(-1) * z_mu_outer, dim=0) / (sum_gamma.unsqueeze(-1).unsqueeze(-1) + 1e-8)

        self.phi.data.copy_(phi.detach())
        self.mu.data.copy_(mu.detach())
        self.cov.data.copy_(cov.detach())

        return phi, mu, cov

    def compute_energy(self, z, phi=None, mu=None, cov=None, size_average=True):
        if phi is None: phi = self.phi
        if mu is None: mu = self.mu
        if cov is None: cov = self.cov

        if cov is None or isinstance(cov, type(None)):
            raise ValueError("Chưa có tham số GMM (cov)! Cần chạy qua tập train để tính toán.")

        k, D, _ = cov.size()
        z_mu = (z.unsqueeze(1) - mu.unsqueeze(0))

        cov_inverse = []
        det_cov = []
        cov_diag = 0
        eps = 1e-12
        device = z.device

        for i in range(k):
            cov_k = cov[i] + torch.eye(D, device=device) * eps
            cov_inverse.append(torch.inverse(cov_k).unsqueeze(0))

            try:
                L = torch.linalg.cholesky(cov_k * (2 * np.pi))
                det_val = L.diagonal(dim1=-2, dim2=-1).prod()
            except Exception:
                sign, logdet = torch.slogdet(cov_k * (2 * np.pi))
                det_val = torch.exp(0.5 * logdet)

            det_cov.append(det_val.unsqueeze(0))
            cov_diag = cov_diag + torch.sum(1.0 / cov_k.diagonal())

        cov_inverse = torch.cat(cov_inverse, dim=0)
        det_cov = torch.cat(det_cov).to(device)

        exp_term_tmp = -0.5 * torch.sum(torch.sum(z_mu.unsqueeze(-1) * cov_inverse.unsqueeze(0), dim=-2) * z_mu, dim=-1)
        max_val = torch.max(exp_term_tmp.clamp(min=0), dim=1, keepdim=True)[0]
        exp_term = torch.exp(exp_term_tmp - max_val)

        sample_energy = -max_val.squeeze() - torch.log(torch.sum(phi.unsqueeze(0) * exp_term / torch.sqrt(det_cov).unsqueeze(0), dim=1) + eps)

        if size_average:
            sample_energy = torch.mean(sample_energy)

        return sample_energy, cov_diag

    def loss_function(self, x, x_hat, z, gamma, lambda_energy, lambda_cov_diag):
        recon_error = torch.mean((x - x_hat) ** 2)
        phi, mu, cov = self.compute_gmm_params(z, gamma)
        sample_energy, cov_diag = self.compute_energy(z, phi, mu, cov)
        loss = recon_error + lambda_energy * sample_energy + lambda_cov_diag * cov_diag
        return loss, sample_energy, recon_error, cov_diag