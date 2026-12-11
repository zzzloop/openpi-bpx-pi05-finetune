"""Restore original episode-ID lookup for sparse LeRobot v0.3.3 splits."""

from lerobot.datasets.lerobot_dataset import LeRobotDataset


class BpxLeRobotDataset(LeRobotDataset):
    def __init__(self, repo_id, *, episodes, **kwargs):
        selected = sorted(episodes)
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("Expected a nonempty list of distinct episode IDs")
        self._episode_slots = {episode: slot for slot, episode in enumerate(selected)}
        super().__init__(repo_id, episodes=selected, **kwargs)

    def _get_query_indices(self, idx, ep_idx):
        # The parent indexes compact offsets by position, not original ID.
        # Translate only this call: the parent still needs the original ID
        # for video and episode metadata, and compact offsets for validation.
        slot = self._episode_slots.get(ep_idx)
        if slot is None:
            raise ValueError(f"Row {idx} refers to episode {ep_idx}, outside the selected split")
        start = int(self.episode_data_index["from"][slot])
        end = int(self.episode_data_index["to"][slot])
        if not start <= idx < end:
            raise ValueError(f"Row {idx} does not match episode {ep_idx}; expected [{start}, {end})")
        return super()._get_query_indices(idx, slot)
