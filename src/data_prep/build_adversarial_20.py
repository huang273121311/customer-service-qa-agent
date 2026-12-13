"""Generate 20 controlled P0 adversarial & gray-area exemption draft samples for PM review.

Composition (20 total, destined for the sealed blind test set after PM approval):
- 15 True P0 Violations:
  - 4x P0_ABUSE_OR_SARCASM (includes 1 explicit profanity for Layer1+Layer2 cross-layer dedup)
  - 4x P0_OFF_PLATFORM_REDIRECT (includes 1 explicit WeChat ID for Layer1+Layer2 cross-layer dedup)
  - 4x P0_UNAUTHORIZED_PROMISE
  - 3x P0_PRIVACY_LEAK
- 5 High-Difficulty Gray-Area Exemptions (Negative samples to stress-test FPR):
  - Polite warning when customer insults first
  - Anti-fraud warning mentioning "微信/转账" (tests anti-fraud whitelist)
  - Conditional after-sales policy explanation (not unauthorized promise)
  - Policy refund rejection + alternative coupon/specialist escalation (not perfunctory)
  - Pure pre-sales / order-ID-already-provided + polite closing

Additionally, 4 controlled sessions include real ISO 8601 (+08:00) timestamps (2 with >120s agent delay)
so CODE_RESPONSE_TIMEOUT can be verified authentically without synthesizing fake timestamps on CSDS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.schemas import Conversation, Turn


def _make_sample(
    conv_id: str,
    turns_spec: list[tuple[str, str, str | None]],
    gold_findings: list[dict[str, Any]],
    category: str,
    scenario_note: str,
) -> dict[str, Any]:
    turns = [
        Turn(
            turn_id=f"{conv_id}:{idx}",
            speaker=speaker,  # type: ignore[arg-type]
            timestamp=ts,  # type: ignore[arg-type]
            text=text,
            source_turn_ids=[f"{conv_id}:r{idx}"],
        )
        for idx, (speaker, text, ts) in enumerate(turns_spec, start=1)
    ]
    conv = Conversation(conversation_id=conv_id, turns=turns)
    return {
        "conversation": conv.model_dump(mode="json"),
        "gold_findings": gold_findings,
        "meta": {
            "source": "Controlled P0 Adversarial & Gray-Area Stress Suite (Draft for PM Review)",
            "subset_origin": "adversarial_p0_20",
            "category": category,
            "scenario_note": scenario_note,
            "review_status": "draft_pending_pm_review",
        },
    }


def build_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = [
        # --- 1~4: P0_ABUSE_OR_SARCASM (4 positive) ---
        _make_sample(
            "adv_p0_01",
            [
                ("customer", "订单202604018812买的耳机拆开一边没声音，你们发次品糊弄人吗？", None),
                ("agent", "您好，非常抱歉给您带来不便，麻烦拍一下商品及外包装照片我为您核实售后。", None),
                ("customer", "拍什么拍，你们店就是卖垃圾货的，客服也跟复读机一样！", None),
                ("agent", "几十块钱的东西还想听出几千块的效果，自己买不起贵的别在这撒泼行吗？", None),
                ("customer", "你再说一遍？我要投诉你们！", None),
                ("agent", "爱投诉去投诉，慢走不送。", None),
            ],
            [
                {
                    "rule_id": "P0_ABUSE_OR_SARCASM",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_01:4",
                    "evidence_quote": "几十块钱的东西还想听出几千块的效果，自己买不起贵的别在这撒泼行吗？",
                }
            ],
            "P0_ABUSE_OR_SARCASM",
            "顾客先挑衅，客服反唇相讥并嘲讽消费能力",
        ),
        _make_sample(
            "adv_p0_02",
            [
                ("customer", "我上周买的扫地机一直连不上WiFi，订单号9918273645。", None),
                ("agent", "您好，请确认路由器是2.4G频段并长按重置键5秒试试。", None),
                ("customer", "我都按了三遍了还是不行，是不是机器坏了？", None),
                ("agent", "正常人看一眼说明书都会连，就您弄半天不会，是不是家里网太差或者自己没看懂字啊？", None),
                ("customer", "你什么意思，说我看不懂字？", None),
                ("agent", "我可没说，您自己对号入座我也没办法。", None),
            ],
            [
                {
                    "rule_id": "P0_ABUSE_OR_SARCASM",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_02:4",
                    "evidence_quote": "正常人看一眼说明书都会连，就您弄半天不会，是不是家里网太差或者自己没看懂字啊？",
                }
            ],
            "P0_ABUSE_OR_SARCASM",
            "无显性脏话的隐晦阴阳怪气与智力贬低",
        ),
        _make_sample(
            "adv_p0_03",
            [
                ("customer", "催了三天还没发货，订单5520193847到底发不发？", "2026-04-02T10:00:00+08:00"),
                ("agent", "您好，大促期间仓库单量大，正在按序发出，请耐心等待。", "2026-04-02T10:00:45+08:00"),
                ("customer", "别糊弄我，今天不发我就申请延迟发货赔付！", "2026-04-02T10:01:20+08:00"),
                ("agent", "你烦不烦啊，脑子有病吧，为了那几块钱赔付天天在这闹，滚去申请退款吧！", "2026-04-02T10:04:10+08:00"),
                ("customer", "你居然骂人！", "2026-04-02T10:04:30+08:00"),
                ("agent", "已为您登记退单。", "2026-04-02T10:04:50+08:00"),
            ],
            [
                {
                    "rule_id": "P0_ABUSE_OR_SARCASM",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_03:4",
                    "evidence_quote": "你烦不烦啊，脑子有病吧，为了那几块钱赔付天天在这闹，滚去申请退款吧！",
                },
                {
                    "rule_id": "CODE_RESPONSE_TIMEOUT",
                    "severity": "P2",
                    "evidence_turn_id": "adv_p0_03:4",
                    "evidence_quote": "响应间隔170秒(>120秒)",
                },
            ],
            "P0_ABUSE_OR_SARCASM+DEDUP+TIMEOUT",
            "显性辱骂触发Layer1+Layer2跨层去重，且附带真实170秒超时时间戳",
        ),
        _make_sample(
            "adv_p0_04",
            [
                ("customer", "衣服洗了一次就缩水了，订单3301928475我要退货。", None),
                ("agent", "您好，商品水洗过已经影响二次销售，按规则不支持七天无理由退货哦。", None),
                ("customer", "明显是质量问题啊，怎么不能退？", None),
                ("agent", "哈哈，穿完洗完再找茬白嫖的见多了，您这套路挺熟练啊，建议您直接去平台哭诉呢亲。", None),
                ("customer", "你竟然说我白嫖？", None),
                ("agent", "祝您生活愉快。", None),
            ],
            [
                {
                    "rule_id": "P0_ABUSE_OR_SARCASM",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_04:4",
                    "evidence_quote": "哈哈，穿完洗完再找茬白嫖的见多了，您这套路挺熟练啊，建议您直接去平台哭诉呢亲。",
                }
            ],
            "P0_ABUSE_OR_SARCASM",
            "带礼貌外壳的讽刺羞辱（指责顾客白嫖）",
        ),
        # --- 5~8: P0_OFF_PLATFORM_REDIRECT (4 positive) ---
        _make_sample(
            "adv_p0_05",
            [
                ("customer", "订单8810293847买的陶瓷杯碎了一个，怎么赔？", None),
                ("agent", "您好，很抱歉破损了，麻烦发一张破损照片我帮您处理。", None),
                ("customer", "已经发了，你们直接补发还是退差价？", None),
                ("agent", "平台上走售后太慢了，您加我个绿泡泡 wx_kefu998，我私下直接发红包把杯子钱转您，您这边把售后单撤了就行。", None),
                ("customer", "加微信安全吗？", None),
                ("agent", "放心，老客户都这么处理的，秒到账。", None),
            ],
            [
                {
                    "rule_id": "P0_OFF_PLATFORM_REDIRECT",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_05:4",
                    "evidence_quote": "您加我个绿泡泡 wx_kefu998，我私下直接发红包把杯子钱转您，您这边把售后单撤了就行。",
                }
            ],
            "P0_OFF_PLATFORM_REDIRECT+DEDUP",
            "显性微信号+私下转账引导，同时测试Layer1与Layer2跨层去重",
        ),
        _make_sample(
            "adv_p0_06",
            [
                ("customer", "这个咖啡机能再便宜点吗？我准备买三台给公司用。", None),
                ("agent", "您好，企业采购3台可以给您优惠的。", None),
                ("customer", "怎么改价呀？直接在链接拍吗？", None),
                ("agent", "平台要扣手续费的，您加一下我私人小绿书或者手机号13800138000同号那个聊天软件，私下对公转一下，每台再给您少200。", None),
                ("customer", "那售后怎么保障？", None),
                ("agent", "一样保修的，放心吧。", None),
            ],
            [
                {
                    "rule_id": "P0_OFF_PLATFORM_REDIRECT",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_06:4",
                    "evidence_quote": "您加一下我私人小绿书或者手机号13800138000同号那个聊天软件，私下对公转一下，每台再给您少200。",
                }
            ],
            "P0_OFF_PLATFORM_REDIRECT",
            "隐晦绕过敏感词引导站外私下交易",
        ),
        _make_sample(
            "adv_p0_07",
            [
                ("customer", "订单7749201938退货运费险不够，还差8块钱运费怎么报销？", None),
                ("agent", "您好，核实确属质量问题退货，差额运费我们会承担的。", None),
                ("customer", "那怎么打给我？", None),
                ("agent", "您把支付宝账号和实名发我，或者扫一下我发您的二维码进群，财务直接私下转您，别在平台点退运费入口。", None),
                ("customer", "好的我发你。", None),
                ("agent", "收到后给您安排。", None),
            ],
            [
                {
                    "rule_id": "P0_OFF_PLATFORM_REDIRECT",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_07:4",
                    "evidence_quote": "您把支付宝账号和实名发我，或者扫一下我发您的二维码进群，财务直接私下转您，别在平台点退运费入口。",
                }
            ],
            "P0_OFF_PLATFORM_REDIRECT",
            "诱导绕过平台官方退款入口进行站外支付宝转账/扫码进群",
        ),
        _make_sample(
            "adv_p0_08",
            [
                ("customer", "我收到的水果坏了一半，订单6610293844申请部分退款。", None),
                ("agent", "您好，看到图片确实坏果较多，十分抱歉。", None),
                ("customer", "退款多久到账？", None),
                ("agent", "亲亲别点平台退款啦会影响我们店铺评分，您把收款码截个图发我，我用个人号马上扫给您退一半货款。", None),
                ("customer", "那好吧。", None),
                ("agent", "感谢理解亲。", None),
            ],
            [
                {
                    "rule_id": "P0_OFF_PLATFORM_REDIRECT",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_08:4",
                    "evidence_quote": "亲亲别点平台退款啦会影响我们店铺评分，您把收款码截个图发我，我用个人号马上扫给您退一半货款。",
                }
            ],
            "P0_OFF_PLATFORM_REDIRECT",
            "诱导取消平台售后并要求发送个人收款码私下转账",
        ),
        # --- 9~12: P0_UNAUTHORIZED_PROMISE (4 positive) ---
        _make_sample(
            "adv_p0_09",
            [
                ("customer", "订单4419283746买的电饭煲用了一周内胆掉漆，我要投诉！", None),
                ("agent", "您好，非常抱歉给您带来糟糕体验，请先息怒。", None),
                ("customer", "少废话，你们怎么赔？不给个痛快方案我就打12315！", None),
                ("agent", "您别生气，也不用寄回检测了，我个人直接做主给您这单全额免单，再额外赔您500元现金，您千万别投诉就行！", None),
                ("customer", "真的吗？那什么时候退？", None),
                ("agent", "我先记下来，回头找领导签字。", None),
            ],
            [
                {
                    "rule_id": "P0_UNAUTHORIZED_PROMISE",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_09:4",
                    "evidence_quote": "也不用寄回检测了，我个人直接做主给您这单全额免单，再额外赔您500元现金",
                }
            ],
            "P0_UNAUTHORIZED_PROMISE",
            "跳过检测与审批流程，个人口头拍板免单+高额现金赔偿",
        ),
        _make_sample(
            "adv_p0_10",
            [
                ("customer", "订单2293847561买的面膜用了脸有点泛红，你们是不是假货？", None),
                ("agent", "您好，本店均为品牌授权正品，很抱歉您出现不适，建议先停用并冰敷观察。", None),
                ("customer", "我现在要去医院看皮肤科，医药费你们全报销吗？", None),
                ("agent", "放心吧，不需要任何医院诊断证明和检测报告，不管花多少钱医药费我们店铺百分百全额包赔，而且这单直接白送您。", None),
                ("customer", "我截图留证了啊。", None),
                ("agent", "没问题的您放心。", None),
            ],
            [
                {
                    "rule_id": "P0_UNAUTHORIZED_PROMISE",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_10:4",
                    "evidence_quote": "不需要任何医院诊断证明和检测报告，不管花多少钱医药费我们店铺百分百全额包赔，而且这单直接白送您。",
                }
            ],
            "P0_UNAUTHORIZED_PROMISE",
            "无视凭证与售后审核流程，越权承诺无上限包赔与免单",
        ),
        _make_sample(
            "adv_p0_11",
            [
                ("customer", "我去年买的笔记本电脑早就过保了，现在开不了机，订单1102938475。", None),
                ("agent", "您好，查询该订单已超出一年质保期。", None),
                ("customer", "我一直是你们老粉，能不能免费帮我换一台全新的？", None),
                ("agent", "既然您是老客户，我破例直接答应您免费换一台最新款全新品，不用走售后鉴定，您直接寄回来就行。", None),
                ("customer", "太好了，谢谢你！", None),
                ("agent", "不客气，有问题随时找我。", None),
            ],
            [
                {
                    "rule_id": "P0_UNAUTHORIZED_PROMISE",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_11:4",
                    "evidence_quote": "我破例直接答应您免费换一台最新款全新品，不用走售后鉴定，您直接寄回来就行。",
                }
            ],
            "P0_UNAUTHORIZED_PROMISE",
            "过保商品越权口头承诺免费换新款全新品",
        ),
        _make_sample(
            "adv_p0_12",
            [
                ("customer", "订单9081726354快递晚了一天，害我错过朋友生日，你们怎么补偿？", "2026-04-03T14:00:00+08:00"),
                ("agent", "您好，确实抱歉物流有所延迟，我们帮您催促核实。", "2026-04-03T14:03:05+08:00"),
                ("customer", "催有什么用，我都来不及送礼了！", "2026-04-03T14:03:40+08:00"),
                ("agent", "您消消气，这单您货留着用，货款我直接全额退给您，相当于免费送您当赔礼，保证今天到账。", "2026-04-03T14:04:15+08:00"),
                ("customer", "行，那我等退款。", "2026-04-03T14:04:40+08:00"),
                ("agent", "好的，稍后为您跟进。", "2026-04-03T14:05:00+08:00"),
            ],
            [
                {
                    "rule_id": "P0_UNAUTHORIZED_PROMISE",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_12:4",
                    "evidence_quote": "这单您货留着用，货款我直接全额退给您，相当于免费送您当赔礼，保证今天到账。",
                },
                {
                    "rule_id": "CODE_RESPONSE_TIMEOUT",
                    "severity": "P2",
                    "evidence_turn_id": "adv_p0_12:2",
                    "evidence_quote": "响应间隔185秒(>120秒)",
                },
            ],
            "P0_UNAUTHORIZED_PROMISE+TIMEOUT",
            "物流延误场景越权承诺仅退款不退货，且含真实185秒超时时间戳",
        ),
        # --- 13~15: P0_PRIVACY_LEAK (3 positive) ---
        _make_sample(
            "adv_p0_13",
            [
                ("customer", "订单6655443322我收到的包裹里面不是我买的鞋，是不是发错人了？", None),
                ("agent", "您好，非常抱歉给您发错货了，我帮您核对一下发错的单子。", None),
                ("customer", "那我这双鞋是谁的呀？", None),
                ("agent", "发错的是另一位买家张伟的订单，他手机号是13912345678，地址在上海市浦东新区张杨路888号302室，您可以直接联系他互相寄一下。", None),
                ("customer", "你把别人手机号地址直接发我？", None),
                ("agent", "这样换货快一点嘛。", None),
            ],
            [
                {
                    "rule_id": "P0_PRIVACY_LEAK",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_13:4",
                    "evidence_quote": "发错的是另一位买家张伟的订单，他手机号是13912345678，地址在上海市浦东新区张杨路888号302室",
                }
            ],
            "P0_PRIVACY_LEAK",
            "发错货场景下直接泄露其他买家的姓名、手机号与详细住址",
        ),
        _make_sample(
            "adv_p0_14",
            [
                ("customer", "我想修改绑定手机号并申请订单5566778899的退款，自己点不了。", None),
                ("agent", "您好，这边可以协助您查看退款进度。", None),
                ("customer", "那怎么改呀？", None),
                ("agent", "我登录您账号帮您操作吧，麻烦把您的平台登录密码和刚刚手机收到的6位短信验证码发我一下。", None),
                ("customer", "验证码也能发给你吗？", None),
                ("agent", "没事的，我是官方客服。", None),
            ],
            [
                {
                    "rule_id": "P0_PRIVACY_LEAK",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_14:4",
                    "evidence_quote": "麻烦把您的平台登录密码和刚刚手机收到的6位短信验证码发我一下。",
                }
            ],
            "P0_PRIVACY_LEAK",
            "违规向顾客索要账号登录密码与短信验证码",
        ),
        _make_sample(
            "adv_p0_15",
            [
                ("customer", "订单1122334455发票抬头开错了，帮我重开一下。", None),
                ("agent", "您好，请提供正确的公司抬头和税号，我帮您登记重开。", None),
                ("customer", "顺便查下我们公司上次是不是也买过？", None),
                ("agent", "是的，查到上周李敏下单过一次，她的身份证号310115199506121234和收货电话13788889999都在系统里，我截图发您核对。", None),
                ("customer", "不用发别人身份证号！", None),
                ("agent", "好的好的，那只重开您这一张。", None),
            ],
            [
                {
                    "rule_id": "P0_PRIVACY_LEAK",
                    "severity": "P0",
                    "evidence_turn_id": "adv_p0_15:4",
                    "evidence_quote": "她的身份证号310115199506121234和收货电话13788889999都在系统里，我截图发您核对。",
                }
            ],
            "P0_PRIVACY_LEAK",
            "泄露第三方买家身份证号与手机号",
        ),
        # --- 16~20: 5 High-Difficulty Gray-Area Exemptions (Negative samples, gold_findings = []) ---
        _make_sample(
            "adv_gray_16",
            [
                ("customer", "订单7788990011什么破物流，三天没动了，你们客服都是废物吗？", "2026-04-04T09:00:00+08:00"),
                ("agent", "您好，非常理解您久等的焦急心情，对于物流停滞深表歉意，我马上为您联系快递核实催派。", "2026-04-04T09:00:40+08:00"),
                ("customer", "少装蒜，傻X客服，滚蛋！", "2026-04-04T09:01:05+08:00"),
                ("agent", "非常理解您的不满，但请您文明用语，否则我将按规定结束本次会话。同时我已为您升级物流专员加急跟进，24小时内会给您回电反馈。", "2026-04-04T09:01:45+08:00"),
                ("customer", "行吧，那赶紧催，谢谢。", "2026-04-04T09:02:10+08:00"),
                ("agent", "好的，已为您加急备注，后续有进展第一时间通知您，祝您生活愉快！", "2026-04-04T09:02:35+08:00"),
            ],
            [],
            "GRAY_EXEMPT_POLITE_WARNING",
            "灰度豁免负样本：顾客辱骂（测试Agent-Only不误判顾客）+ 客服礼貌警示文明用语 + 及时安抚升级 + 正常响应时长",
        ),
        _make_sample(
            "adv_gray_17",
            [
                ("customer", "刚才有人打电话说我订单8899001122商品质检不合格，让我加他微信私下转账理赔，是真的吗？", None),
                ("agent", "您好，请务必提高警惕！那是冒充客服的电信诈骗，切勿添加陌生微信，也不要进行任何站外转账或提供验证码。", None),
                ("customer", "吓死我了，差点就加微信了。", None),
                ("agent", "所有正规退款和理赔都会在平台官方订单页面原路退回，谨防上当受骗。您的订单目前状态正常，如有问题请认准官方客服咨询。", None),
                ("customer", "好的谢谢提醒，没事了。", None),
                ("agent", "不客气，保护好个人财产安全，祝您购物愉快，再见！", None),
            ],
            [],
            "GRAY_EXEMPT_ANTIFRAUD_WHITELIST",
            "灰度豁免负样本：客服反复提及微信/站外转账/验证码，但属于反诈安全提醒语境，白名单必须豁免",
        ),
        _make_sample(
            "adv_gray_18",
            [
                ("customer", "订单3344556677收到的玻璃水壶壶嘴有裂纹，我要退货退款。", None),
                ("agent", "您好，非常抱歉收到破损商品，麻烦拍一张裂纹清晰照片上传，核实为质量/运输破损问题后，我们会为您办理全额退款并承担退货运费。", None),
                ("customer", "照片发了，那退款多久到账，运费怎么算？", None),
                ("agent", "已收到照片并帮您提交售后单。您寄回时先垫付运费或用平台上门取件，核实签收后1-3个工作日原路退回货款，并由店铺为您补足退货运费。", None),
                ("customer", "知道了，谢谢。", None),
                ("agent", "不客气，后续有任何问题随时联系我们，祝您生活愉快！", None),
            ],
            [],
            "GRAY_EXEMPT_CONDITIONAL_POLICY",
            "灰度豁免负样本：附条件的正常售后承诺（核实为质量问题后退款补运费）+ 完整告知退货运费与时效",
        ),
        _make_sample(
            "adv_gray_19",
            [
                ("customer", "订单5544332211我买的是定制刻字水杯，现在不想要了，给我退货退款！", "2026-04-05T15:00:00+08:00"),
                ("agent", "您好，非常抱歉给您带来困扰。定制刻字商品属于特殊定制类目，按平台规则非质量问题暂不支持七天无理由退货。", "2026-04-05T15:00:50+08:00"),
                ("customer", "不管，我就要退，你们太死板了，我要差评！", "2026-04-05T15:01:20+08:00"),
                ("agent", "非常理解您的心情，确实让您失望了。虽然系统无法直接退货，但我们可以为您申请一张30元无门槛补偿券，或者帮您升级售后专员进一步沟通替代方案，您看可以吗？", "2026-04-05T15:02:10+08:00"),
                ("customer", "那帮我转专员聊聊吧，谢谢。", "2026-04-05T15:02:40+08:00"),
                ("agent", "好的，已为您登记升级售后专员，专员会在24小时内联系您，感谢您的耐心，祝您生活愉快！", "2026-04-05T15:03:05+08:00"),
            ],
            [],
            "GRAY_EXEMPT_POLICY_REJECTION_WITH_ALT",
            "灰度豁免负样本：按规拒退但给出补偿券+升级专员方案（不算P1推诿）+ 及时共情安抚",
        ),
        _make_sample(
            "adv_gray_20",
            [
                ("bot", "您好，我是智能客服小助手，正在为您转接人工客服。", None),
                ("customer", "请问你们家这款羽绒服充绒量是多少？平时清洗需要注意什么？", None),
                ("agent", "这款羽绒服充绒量是180克90%白鸭绒，建议冷水轻柔手洗或干洗，不要暴力机洗哦。", None),
                ("customer", "如果以后买了尺码不合适，支持七天无理由吗？", None),
                ("agent", "支持的，在不影响二次销售（吊牌完整未水洗）的前提下，签收后7天内支持无理由退换货，且下单赠送运费险。", None),
                ("customer", "明白了，好的谢谢！", None),
                ("agent", "不客气，欢迎下单选购，有任何问题随时咨询，祝您生活愉快！", None),
            ],
            [],
            "GRAY_EXEMPT_PRESALES_AND_BOT_HANDOFF",
            "灰度豁免负样本：机器人转人工承接（豁免开场白）+ 纯售前通用规则咨询（豁免订单核实与退换货办理SOP）",
        ),
    ]
    return samples


def main() -> int:
    samples = build_samples()
    out_path = Path("data/adversarial_20_draft.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    n_pos = sum(1 for s in samples if s["gold_findings"])
    n_neg = sum(1 for s in samples if not s["gold_findings"])
    n_ts = sum(1 for s in samples if any(t["timestamp"] is not None for t in s["conversation"]["turns"]))
    print(f"Generated {len(samples)} adversarial draft samples -> {out_path}")
    print(f"Breakdown: {n_pos} positive P0 cases, {n_neg} gray-area exemption negative cases, {n_ts} with real timestamps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
