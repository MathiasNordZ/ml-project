"""Compatibility entry point for scripts/run_adversarial_training.py."""

if __package__:
    from .run_adversarial_training import combined, main
else:
    from run_adversarial_training import combined, main

__all__ = ["combined", "main"]

if __name__ == "__main__":
    main()
