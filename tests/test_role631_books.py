import pytest
from tools.role631_books import summarize


def trade(gross,net):
    return dict(gross_usd=gross,net_usd=net,spread_usd=.25,slippage_usd=.25,
                financing_usd=-.25,commission_usd=.75,close_reason="SL")


def test_full_ledger_order_matters_even_when_balance_matches():
    a,b=trade(4,3),trade(-2,-3)
    assert summarize([a,b],0)[1]["ledger_sha256"]!=summarize([b,a],0)[1]["ledger_sha256"]


def test_extra_cent_and_empty_books_rejected():
    t=trade(4,3);t["commission_usd"]+=.01
    with pytest.raises(ValueError,match="trade cost"): summarize([t],3)
    with pytest.raises(ValueError,match="empty"): summarize([],0)
