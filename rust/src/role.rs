//! A stable role and a replaceable implementation in a single-threaded module graph.
use crate::{Budget, Failure, Module};
use std::{cell::RefCell, num::NonZeroU8, rc::Rc};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub model: String,
    /// Bytes of external model weights used by the occupant; zero for an in-process learner built from scratch.
    pub weights_bytes: u64,
}

/// The current implementation of a responsibility. Learned state belongs to its backend.
pub struct Occupant<I, O> {
    pub profile: Profile,
    backend: Box<dyn Module<I, O>>,
}

impl<I, O> Occupant<I, O> {
    pub fn new(profile: Profile, backend: impl Module<I, O> + 'static) -> Self {
        Self { profile, backend: Box::new(backend) }
    }
}

/// An office retains its ID, architectural order and typed request/reply contract across appointments.
pub struct Role<I, O> {
    id: Rc<str>,
    order: NonZeroU8,
    active: Rc<RefCell<Occupant<I, O>>>,
}

impl<I, O> Clone for Role<I, O> {
    fn clone(&self) -> Self {
        Self { id: self.id.clone(), order: self.order, active: self.active.clone() }
    }
}

impl<I, O> Role<I, O> {
    pub fn new(id: &str, order: NonZeroU8, default: Occupant<I, O>) -> Self {
        Self { id: Rc::from(id), order, active: Rc::new(RefCell::new(default)) }
    }

    /// Appoint an initial occupant at the base of a hierarchy. The caller defines the task contract.
    pub fn order_one(id: &str, default: Occupant<I, O>) -> Self {
        Self::new(id, NonZeroU8::MIN, default)
    }

    pub fn id(&self) -> &str { &self.id }
    pub fn order(&self) -> u8 { self.order.get() }

    pub fn profile(&self) -> Result<Profile, Failure> {
        self.active.try_borrow().map(|m| m.profile.clone()).map_err(|_| Failure::BackendUnavailable)
    }

    /// Swap between calls; return the previous live occupant (including its state).
    /// If the role is currently executing, return the incoming occupant to its owner.
    pub fn replace(&self, next: Occupant<I, O>) -> Result<Occupant<I, O>, Occupant<I, O>> {
        match self.active.try_borrow_mut() {
            Ok(mut current) => Ok(std::mem::replace(&mut *current, next)),
            Err(_) => Err(next),
        }
    }
}

impl<I, O> Module<I, O> for Role<I, O> {
    fn invoke(&mut self, input: &I, budget: Budget) -> Result<O, Failure> {
        if budget.tokens == 0 || budget.latency_ms == 0 { return Err(Failure::BudgetExhausted); }
        self.active.try_borrow_mut().map_err(|_| Failure::BackendUnavailable)?
            .backend.invoke(input, budget)
    }
}
