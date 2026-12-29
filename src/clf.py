import numpy as np, torch


def prep(F):
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    return F.astype(np.float32)


def fit(X, Y, n_cls, wd=1e-3, iters=200, device="cpu"):
    X = torch.from_numpy(X).to(device)
    if Y.ndim == 1:
        T = torch.nn.functional.one_hot(torch.from_numpy(Y).long(), n_cls).float()
    else:
        T = torch.from_numpy(Y.astype(np.float32))
    T = T.to(device)
    W = torch.zeros(X.shape[1], n_cls, device=device, requires_grad=True)
    b = torch.zeros(n_cls, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W, b],
        lr=1,
        max_iter=iters,
        history_size=20,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )
    scale = 10.0

    def closure():
        opt.zero_grad()
        z = scale * X @ W + b
        loss = -(T * torch.log_softmax(z, 1)).sum(1).mean() + wd * (W**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach(), scale


def predict_proba(model, X):
    W, b, s = model
    X = torch.from_numpy(X).to(W.device)
    return torch.softmax(s * X @ W + b, 1).cpu().numpy()


def accuracy(model, X, y):
    return float((predict_proba(model, X).argmax(1) == y).mean())
