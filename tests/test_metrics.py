import torch
from src.segmentation import dice_loss, dice_score

def test_perfect_dice():
    target=torch.ones((1,1,8,8,8)); logits=torch.full_like(target,10.)
    assert dice_loss(logits,target).item()<0.01
    assert dice_score(target>0,target>0)>0.99

def test_empty_dice_is_finite():
    assert torch.isfinite(dice_loss(torch.zeros((1,1,4,4,4)),torch.zeros((1,1,4,4,4))))
