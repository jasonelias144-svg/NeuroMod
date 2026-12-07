"""Isolate the controller input supplied by the original cross-world memory."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v4.0.0"))
import cross_substrate_switcher as ref


class PriorProbe(ref.NeuroModWorldviewSwitcher):
    """Run the release's ordinary campaign, changing only the prior read by a controller."""
    def __init__(self, trained, neutralize):
        super().__init__(trained.topo_genome, trained.sphere_genome, trained.abyss_genome, trained.phys_genome)
        self.neutralize = neutralize
        self.crossings = 0

    def _run_stage(self, domain, seed):
        prior = self.worldview.hostility_prior
        eligible = ref.detect_substrate(domain) in (ref.SUBSTRATE_SPHERE_3D, ref.SUBSTRATE_ABYSS_MANTA)
        self.crossings += int(eligible and prior > 0.45)
        if self.neutralize:
            self.worldview.hostility_prior = 0.35  # the release's fresh-mission controller input
        try:
            return super()._run_stage(domain, seed)
        finally:
            self.worldview.hostility_prior = prior


def main():
    print("seed\tcampaign\tcarry_score\tneutral_score\tcarry_threshold_crossings\tdifferent_stage_scores", flush=True)
    for seed in (7, 19, 36, 42, 99):
        trained = ref.train_seed_switcher(seed, ref.SwitcherEngramBank())
        live = PriorProbe(trained, neutralize=False)
        neutral = PriorProbe(trained, neutralize=True)
        for index, campaign in enumerate(ref.CAMPAIGN_BENCHMARKS):
            eval_seed = seed * 1000 + index * 100 + 53
            before = live.crossings
            base = live.run_campaign(campaign, eval_seed).stage_scores
            other = neutral.run_campaign(campaign, eval_seed).stage_scores
            active = live.crossings - before
            diff = sum(a != b for a, b in zip(base, other))
            print(seed, campaign.name, f"{sum(base)/4:.9f}", f"{sum(other)/4:.9f}",
                  active, diff, sep="\t", flush=True)


if __name__ == "__main__":
    main()
