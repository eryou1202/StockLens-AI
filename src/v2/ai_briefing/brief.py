"""Only public headlines leave the machine for optional summarization."""
import json
import os
import re
from datetime import date, timedelta

import requests


def tags(day, r5, r20, percentile, amount):
    flags = []
    if r5 is None or r20 is None:
        flags.append("⚠️ 近期行情不完整")
    elif r5 > .12 or r20 > .25:
        flags.append("⚠️ 近期涨幅偏大")
    else:
        flags.append("✓ 近期未暴涨")
    if percentile is not None and percentile >= .85:
        flags.append("⚠️ 波动偏高")
    if amount is None or amount < 1e8:
        flags.append("⚠️ 成交偏少，留意流动性")
    if date.fromisoformat(day).month in {1, 4, 8, 10}:
        flags.append("📅 财报窗口，关注业绩变化")
    return flags


def _news(symbol, first, day):
    from curl_cffi import requests as client
    query = {"uid": "", "keyword": symbol[:6], "type": ["cmsArticleWebOld"], "client": "web",
             "clientType": "web", "clientVersion": "curr",
             "param": {"cmsArticleWebOld": {"searchScope": "default", "sort": "default",
                       "pageIndex": 1, "pageSize": 10, "preTag": "<em>", "postTag": "</em>"}}}
    response = client.get("https://search-api-web.eastmoney.com/search/jsonp",
                          params={"cb": "jQuery", "param": json.dumps(query)},
                          headers={"Referer": "https://so.eastmoney.com/"}, timeout=8)
    response.raise_for_status()
    text = response.text
    items = json.loads(text[text.index("{"):text.rindex("}")+1])["result"]["cmsArticleWebOld"]
    return [item["date"][:10] + " 新闻检索 · " + re.sub("<[^>]+>", "", item["title"])[:100]
            for item in items if first <= item["date"][:10] <= day][:6]


def _announcements(symbol, first, day):
    response = requests.get("https://np-anotice-stock.eastmoney.com/api/security/ann",
                            params=dict(stock_list=symbol[:6], ann_type="A", page_index=1,
                                        page_size=10, sr=-1, sort_field="notice_date",
                                        begin_time=first, end_time=day), timeout=(3, 5))
    response.raise_for_status()
    items = response.json()["data"]["list"]
    return [item["notice_date"][:10] + " 公司公告 · " + item["title"][:100]
            for item in items if first <= item["notice_date"][:10] <= day][:6]


def headlines(symbol, day):
    first = (date.fromisoformat(day) - timedelta(days=6)).isoformat()
    titles = []
    failed = False
    for source in (_announcements, _news):
        try:
            titles.extend(source(symbol, first, day))
        except Exception:
            failed = True
    if failed and not titles:
        raise RuntimeError("incomplete news coverage")
    return sorted(set(titles), reverse=True)


from .coach import ask, config


def summarize(titles):
    return ask("只根据标题提炼sentiment取利好、中性、利空、无重大消息，summary为60字内中文总结，catalysts、risks为最多2条字符串数组。标记减持、解禁、预亏、问询，避免把同板块消息误归个股。",titles)


def brief(symbol, day, flags, fetch=headlines, llm=summarize):
    result = dict(tags=flags, titles=[], mode="规则排雷", sentiment="未评估",
                  summary="未获取到近七日新闻，仅展示行情风险。", catalysts=[], risks=[])
    try:
        titles = fetch(symbol, day)
        if not titles:
            return result
        result.update(titles=titles, summary="未启用 AI 摘要，请核对下方新闻原文。")
        result["tags"] = flags + ["⚠️ 标题涉及"+k for k in ("减持","解禁","预亏","问询") if any(k in t for t in titles)]
        if not config()[2]:
            return result
        data = llm(titles)
        if data["sentiment"] not in ("利好", "中性", "利空", "无重大消息"):
            raise ValueError("invalid sentiment")
        if not all(isinstance(data[k], list) and all(isinstance(v, str) for v in data[k])
                   for k in ("catalysts", "risks")) or not isinstance(data["summary"], str):
            raise ValueError("invalid summary")
        result.update(mode="AI 摘要", sentiment=data["sentiment"], summary=data["summary"][:60],
                      catalysts=data["catalysts"][:2], risks=data["risks"][:2])
    except Exception:
        result["summary"] = ("摘要服务暂不可用，请核对新闻标题。" if result["titles"]
                             else "新闻服务暂不可用，仅展示行情风险。")
    return result
