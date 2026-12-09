import torch
from neuromod2.listening_window import ListeningWindow


def test_room_corrections_are_independent_and_survive_reload():
    model = ListeningWindow()
    model.fit_buffer([[1, 3, 4], [2, 1, 3]])
    assert model.choose("circle", 0, 0.5, [1, 2]) == 0
    model.tune_room("circle", 3, 4, 5)
    restored = ListeningWindow(model.snapshot())
    assert restored.choose("circle", 3, 5, [1, 3, 4, 5]) == 4
    assert restored.choose("ensemble", 3, 5, [1, 3, 4, 5]) == 1
    assert torch.allclose(
        restored(torch.tensor([8.0, 3.0], dtype=torch.float64)),
        torch.tensor(11.0, dtype=torch.float64),
    )
