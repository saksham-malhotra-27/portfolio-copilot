"""Unit tests for what the CLI prints."""

from portfolio_copilot.cli import main as cli_main


def test_token_line_shows_the_turn_and_the_thread(capsys):
    before = {"input_tokens": 1000, "output_tokens": 200}
    after = {"input_tokens": 3500, "output_tokens": 450}

    cli_main._print_token_usage(before, after)

    assert capsys.readouterr().out.strip() == (
        "[tokens: this turn 2,500 in / 250 out, thread 3,500 in / 450 out]"
    )
