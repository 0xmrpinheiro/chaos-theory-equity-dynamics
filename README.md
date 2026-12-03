# Chaos Theory & Equity Dynamics (moved)

**This project is now part of
[chaos-theory-crypto-dynamics](https://github.com/0xmrpinheiro/chaos-theory-crypto-dynamics).**
One script there handles both crypto and stocks. It scores ARIMA one step ahead
against two naive baselines, and it checks its input more strictly than the
script here. Please use that version.

The old command

```sh
python stock_prediction.py --ticker AAPL --start 2020-01-01 --end 2025-01-01 --holdout 20
```

is now

```sh
python crypto_prediction.py --asset equity --ticker AAPL --start 2020-01-01 --end 2025-01-01 --holdout 20
```

The offline example needs no market data:

```sh
python crypto_prediction.py --asset equity --sample --holdout 20 --plot equity-demo.png
```

Install steps are in the [new README](https://github.com/0xmrpinheiro/chaos-theory-crypto-dynamics#quick-start).

Licensed under [GPL-3.0](LICENSE).