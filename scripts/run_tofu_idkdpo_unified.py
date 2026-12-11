#!/usr/bin/env python3
"""Run Open-Unlearning IdkDPO with the frozen TOFU dataset/evaluator adapter."""


def main():
    from run_tofu_gradient_unified import main as run_unified

    return run_unified("idkdpo")


if __name__ == "__main__":
    main()
