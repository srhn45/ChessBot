import torch
import torch.nn.functional as F

def collate_fn(batch):
    input_tensors = torch.stack([item[0] for item in batch])  # (B, 16, 8, 8)
    move_labels = torch.tensor([item[1] for item in batch], dtype=torch.long)  # (B,)
    value_labels = torch.tensor([item[2] for item in batch], dtype=torch.float32)  # (B,)
    legal_moves_list = [item[3] for item in batch]  # list of lists

    return input_tensors, move_labels, value_labels, legal_moves_list

def restricted_cross_entropy(logits, targets, legal_indices_list):
    batch_size = logits.size(0)
    losses = []

    for i in range(batch_size):
        legal_indices = legal_indices_list[i]
        legal_logits = torch.index_select(logits[i], 0, torch.tensor(legal_indices, device=logits.device))

        target = targets[i].item()
        if target not in legal_indices:
            raise ValueError(f"Target move {target} not in legal moves: {legal_indices}")
        
        target_idx_in_legal = legal_indices.index(target)
        loss = F.cross_entropy(legal_logits.unsqueeze(0), torch.tensor([target_idx_in_legal], device=logits.device))
        losses.append(loss)

    return torch.mean(torch.stack(losses))


