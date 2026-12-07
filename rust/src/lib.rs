//! A single delegation along a module tree. The limits are upper bounds.

pub mod role;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Budget {
    pub depth: u32,
    pub latency_ms: u64,
    pub tokens: u64,
}

impl Budget {
    /// Allocate three fifths of each resource, rounded down, for one child.
    /// Returns None when there is no remaining call depth or usable allowance.
    pub fn child(self) -> Option<Self> {
        fn three_fifths(value: u64) -> u64 {
            (u128::from(value) * 3 / 5) as u64
        }
        let depth = self.depth.checked_sub(1)?;
        let latency_ms = three_fifths(self.latency_ms);
        let tokens = three_fifths(self.tokens);
        if latency_ms == 0 || tokens == 0 {
            return None;
        }
        Some(Self { depth, latency_ms, tokens })
    }
}

#[cfg(test)]
mod tests {
    use super::Budget;

    #[test]
    fn normal_allocation_matches_the_recorded_example_rule() {
        let parent = Budget { depth: 3, latency_ms: 1_000, tokens: 500 };
        assert_eq!(parent.child(), Some(Budget { depth: 2, latency_ms: 600, tokens: 300 }));
    }

    #[test]
    fn a_small_parent_bounds_the_child() {
        let parent = Budget { depth: 2, latency_ms: 20, tokens: 10 };
        assert_eq!(parent.child(), Some(Budget { depth: 1, latency_ms: 12, tokens: 6 }));
    }

    #[test]
    fn exhausted_calls_are_declined() {
        for (depth, latency_ms, tokens) in [(0, 10, 10), (4, 0, 10), (4, 10, 0), (4, 10, 1)] {
            assert_eq!(Budget { depth, latency_ms, tokens }.child(), None);
        }
    }

    #[test]
    fn nested_limits_decrease_at_each_boundary_including_maximum_input() {
        for allowance in (0..=257).chain([u64::MAX]) {
            let mut current = Budget { depth: 10, latency_ms: allowance, tokens: allowance };
            while let Some(next) = current.child() {
                assert_eq!(next.depth + 1, current.depth);
                assert!(next.latency_ms < current.latency_ms);
                assert!(next.tokens < current.tokens);
                current = next;
            }
        }
    }
}

/// A leaf and a whole group can serve the same request through this interface.
pub trait Module<I, O> {
    fn invoke(&mut self, input: &I, budget: Budget) -> Result<O, Failure>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    BudgetExhausted,
    NoVerifiedCandidate,
    BackendUnavailable,
}

pub struct Specialist<F>(pub F);

impl<I, O, F: FnMut(&I) -> O> Module<I, O> for Specialist<F> {
    fn invoke(&mut self, input: &I, budget: Budget) -> Result<O, Failure> {
        if budget.latency_ms == 0 || budget.tokens == 0 {
            return Err(Failure::BudgetExhausted);
        }
        Ok((self.0)(input))
    }
}

/// Verification is a local predicate. A successful peer gets the first try next time.
pub struct Cascade<I, O, V> {
    children: Vec<Box<dyn Module<I, O>>>,
    verify: V,
}

impl<I, O, V: Fn(&I, &O) -> bool> Cascade<I, O, V> {
    pub fn new(children: Vec<Box<dyn Module<I, O>>>, verify: V) -> Self {
        Self { children, verify }
    }
}

impl<I, O, V: Fn(&I, &O) -> bool> Module<I, O> for Cascade<I, O, V> {
    fn invoke(&mut self, input: &I, mut remaining: Budget) -> Result<O, Failure> {
        let mut failure = Failure::NoVerifiedCandidate;
        for (index, child) in self.children.iter_mut().enumerate() {
            let allocation = remaining.child().ok_or(Failure::BudgetExhausted)?;
            // A sibling cannot reserve an allowance already granted to an earlier child.
            remaining.latency_ms -= allocation.latency_ms;
            remaining.tokens -= allocation.tokens;
            match child.invoke(input, allocation) {
                Ok(candidate) if (self.verify)(input, &candidate) => {
                    self.children.swap(0, index);
                    return Ok(candidate);
                }
                Err(Failure::BudgetExhausted) => failure = Failure::BudgetExhausted,
                _ => {}
            }
        }
        Err(failure)
    }
}

pub mod v2;
pub mod v3;
pub mod v4;
