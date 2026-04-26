"""
Tool Calling 工具集
包含：查询房价 / 查询天气 / 查询周边POI
Agent会根据用户意图动态选择调用哪些工具
"""
import json
import requests
from typing import Optional
from datetime import datetime, timedelta


# ============================================================
# Tool 1: 查询酒店房价（模拟数据，可对接真实OTA API）
# ============================================================
MOCK_ROOM_DATA = {
    "全季": {
        "大床房": {"price_range": (280, 380), "floors": "8~15层", "size": "22㎡", "tags": ["含早", "免费WiFi"]},
        "高级大床房": {"price_range": (330, 450), "floors": "15~22层", "size": "25㎡", "tags": ["含早", "隔音窗", "高楼层"]},
        "景观大床房": {"price_range": (380, 520), "floors": "20层以上", "size": "28㎡", "tags": ["含早", "城市景观", "朝南安静"]},
        "双床房": {"price_range": (300, 400), "floors": "8~18层", "size": "24㎡", "tags": ["含早", "适合出差两人"]},
    },
    "汉庭": {
        "标准大床房": {"price_range": (180, 260), "floors": "3~8层", "size": "18㎡", "tags": ["免费WiFi", "经济实惠"]},
        "高级大床房": {"price_range": (220, 320), "floors": "8~15层", "size": "22㎡", "tags": ["含早", "高楼层"]},
    },
    "桔子": {
        "精品大床房": {"price_range": (350, 480), "floors": "5~12层", "size": "26㎡", "tags": ["含早", "设计感", "精品酒店"]},
    },
    "漫心": {
        "豪华大床房": {"price_range": (500, 750), "floors": "10~20层", "size": "35㎡", "tags": ["含早", "豪华配置", "中高端"]},
    }
}

def search_room_price(
    brand: str = "全季",
    city: str = "上海",
    checkin: str = None,
    checkout: str = None,
    room_type: str = None,
    prefer_high_floor: bool = False,
    prefer_quiet: bool = False
) -> dict:
    """
    查询酒店房价和可用房型
    
    Args:
        brand: 酒店品牌（全季/汉庭/桔子/漫心）
        city: 城市
        checkin: 入住日期 YYYY-MM-DD
        checkout: 退房日期 YYYY-MM-DD
        room_type: 指定房型（可选）
        prefer_high_floor: 是否偏好高楼层
        prefer_quiet: 是否偏好安静房间
    
    Returns:
        可用房型列表及价格
    """
    if checkin is None:
        checkin = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
    if checkout is None:
        checkout = (datetime.now() + timedelta(days=8)).strftime("%Y-%m-%d")

    brand_data = MOCK_ROOM_DATA.get(brand, MOCK_ROOM_DATA["全季"])
    
    import random
    random.seed(hash(checkin) % 100)  # 相同日期返回相同价格（模拟）

    available_rooms = []
    for name, info in brand_data.items():
        # 根据偏好过滤
        if prefer_high_floor and "高楼层" not in info["tags"] and "景观" not in name:
            continue
        if prefer_quiet and "安静" not in " ".join(info["tags"]) and "景观" not in name:
            continue
        if room_type and room_type not in name:
            continue

        price = random.randint(*info["price_range"])
        available_rooms.append({
            "room_type": name,
            "price": price,
            "floors": info["floors"],
            "size": info["size"],
            "tags": info["tags"],
            "available": True,
            "member_price": int(price * 0.9)  # 会员9折
        })

    return {
        "brand": brand,
        "city": city,
        "checkin": checkin,
        "checkout": checkout,
        "hotel_name": f"{brand}{city}南京西路店（示例）",
        "rooms": available_rooms,
        "note": "以上价格为参考价，实际价格以预订页面为准"
    }


# ============================================================
# Tool 2: 查询目的地天气（使用和风天气API，或mock数据）
# ============================================================
WEATHER_MOCK = {
    "上海": {"weather": "晴转多云", "temp_low": 18, "temp_high": 27, "humidity": 65, "wind": "东南风3级", "aqi": "良"},
    "北京": {"weather": "晴", "temp_low": 12, "temp_high": 24, "humidity": 40, "wind": "北风2级", "aqi": "良"},
    "广州": {"weather": "多云", "temp_low": 22, "temp_high": 30, "humidity": 78, "wind": "南风2级", "aqi": "优"},
    "成都": {"weather": "阴转小雨", "temp_low": 16, "temp_high": 22, "humidity": 82, "wind": "微风", "aqi": "良"},
    "杭州": {"weather": "晴", "temp_low": 17, "temp_high": 26, "humidity": 60, "wind": "东风2级", "aqi": "优"},
    "深圳": {"weather": "多云", "temp_low": 23, "temp_high": 31, "humidity": 75, "wind": "南风2级", "aqi": "良"},
}

def get_weather(city: str, date: str = None, api_key: str = None) -> dict:
    """
    查询目的地天气信息，辅助客人决策出行
    
    Args:
        city: 城市名称
        date: 日期 YYYY-MM-DD（默认当天）
        api_key: 和风天气API Key（可选，无则使用mock数据）
    
    Returns:
        天气信息字典
    """
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")

    # 有API Key时调用真实接口
    if api_key and api_key != "your_weather_api_key_here":
        try:
            # 和风天气逐日预报API
            url = f"https://devapi.qweather.com/v7/weather/7d?location={city}&key={api_key}"
            resp = requests.get(url, timeout=5)
            data = resp.json()
            if data.get("code") == "200":
                daily = data["daily"][0]
                return {
                    "city": city,
                    "date": date,
                    "weather": daily["textDay"],
                    "temp_low": int(daily["tempMin"]),
                    "temp_high": int(daily["tempMax"]),
                    "humidity": int(daily["humidity"]),
                    "wind": f"{daily['windDirDay']}{daily['windScaleDay']}级",
                    "aqi": "未知",
                    "source": "和风天气API"
                }
        except Exception as e:
            print(f"[Weather] API调用失败: {e}，使用mock数据")

    # 使用mock数据
    mock = WEATHER_MOCK.get(city, {
        "weather": "晴", "temp_low": 15, "temp_high": 25,
        "humidity": 60, "wind": "微风", "aqi": "良"
    })

    # 出行建议
    suggestions = []
    if "雨" in mock["weather"]:
        suggestions.append("建议携带雨伞")
    if mock["temp_high"] - mock["temp_low"] > 10:
        suggestions.append("昼夜温差较大，注意增减衣物")
    if mock["temp_high"] > 30:
        suggestions.append("天气较热，做好防晒")

    return {
        "city": city,
        "date": date,
        "weather": mock["weather"],
        "temp_low": mock["temp_low"],
        "temp_high": mock["temp_high"],
        "humidity": mock["humidity"],
        "wind": mock["wind"],
        "aqi": mock["aqi"],
        "suggestions": suggestions,
        "source": "模拟数据（配置真实API Key后使用实时数据）"
    }


# ============================================================
# Tool 3: 查询酒店周边POI（高德地图API，或mock数据）
# ============================================================
MOCK_POI = {
    "上海南京西路": {
        "地铁": ["2号线南京西路站(180m)", "2/7号线静安寺站(500m)"],
        "景点": ["外滩(3km)", "南京路步行街(1.2km)", "人民广场(800m)"],
        "餐饮": ["避风塘(200m)", "鼎泰丰(400m)", "麦当劳(100m)"],
        "便利": ["全家便利店(50m)", "屈臣氏(300m)", "建设银行ATM(150m)"],
    },
    "北京王府井": {
        "地铁": ["1号线王府井站(200m)", "8号线王府井站(300m)"],
        "景点": ["故宫(1.5km)", "天安门广场(1.8km)", "王府井步行街(200m)"],
        "餐饮": ["全聚德烤鸭(500m)", "东来顺(300m)"],
        "便利": ["7-11(80m)", "中国银行ATM(200m)"],
    },
}

def search_nearby_poi(
    hotel_address: str,
    poi_types: list = None,
    radius_meters: int = 1000,
    api_key: str = None
) -> dict:
    """
    查询酒店周边兴趣点（交通、景点、餐饮等）
    
    Args:
        hotel_address: 酒店地址或位置描述
        poi_types: 查询类型列表（地铁/景点/餐饮/便利）
        radius_meters: 查询半径（米）
        api_key: 高德地图API Key
    
    Returns:
        周边POI信息
    """
    if poi_types is None:
        poi_types = ["地铁", "景点", "餐饮", "便利"]

    # 有API Key时调用真实接口
    if api_key and api_key != "your_amap_api_key_here":
        try:
            # 高德周边搜索API
            type_map = {"地铁": "150500", "景点": "110000", "餐饮": "050000", "便利": "060100"}
            results = {}
            for pt in poi_types:
                amap_type = type_map.get(pt, "")
                url = (f"https://restapi.amap.com/v3/place/around?"
                       f"keywords=&types={amap_type}&location=auto"
                       f"&radius={radius_meters}&key={api_key}&output=json")
                resp = requests.get(url, timeout=5)
                data = resp.json()
                if data.get("status") == "1":
                    pois = data.get("pois", [])[:3]
                    results[pt] = [f"{p['name']}({p['distance']}m)" for p in pois]
            return {"address": hotel_address, "radius": radius_meters, "pois": results, "source": "高德地图API"}
        except Exception as e:
            print(f"[POI] API调用失败: {e}，使用mock数据")

    # 使用mock数据，模糊匹配地址
    mock_key = None
    for key in MOCK_POI:
        if any(k in hotel_address for k in key.split()):
            mock_key = key
            break

    mock_pois = MOCK_POI.get(mock_key, {
        "地铁": ["最近地铁站(约500m，建议到店确认)"],
        "景点": ["周边景点信息请咨询前台"],
        "餐饮": ["酒店大堂餐厅(楼内)"],
        "便利": ["前台可提供详细周边地图"]
    })

    filtered = {k: v for k, v in mock_pois.items() if k in poi_types}
    return {
        "address": hotel_address,
        "radius": radius_meters,
        "pois": filtered,
        "source": "模拟数据（配置高德API Key后使用实时数据）"
    }


# ============================================================
# 工具注册表（供Agent调用）
# ============================================================
TOOLS_REGISTRY = {
    "search_room_price": {
        "function": search_room_price,
        "description": "查询华住旗下酒店的可用房型和参考价格",
        "parameters": ["brand", "city", "checkin", "checkout", "prefer_high_floor", "prefer_quiet"],
    },
    "get_weather": {
        "function": get_weather,
        "description": "查询目的地城市的天气预报，用于辅助客人出行决策",
        "parameters": ["city", "date"],
    },
    "search_nearby_poi": {
        "function": search_nearby_poi,
        "description": "查询酒店周边的地铁、景点、餐饮等兴趣点信息",
        "parameters": ["hotel_address", "poi_types"],
    },
}


def call_tool(tool_name: str, **kwargs) -> dict:
    """统一工具调用入口"""
    if tool_name not in TOOLS_REGISTRY:
        return {"error": f"未知工具: {tool_name}"}
    try:
        result = TOOLS_REGISTRY[tool_name]["function"](**kwargs)
        return {"tool": tool_name, "status": "success", "result": result}
    except Exception as e:
        return {"tool": tool_name, "status": "error", "error": str(e)}


if __name__ == "__main__":
    # 测试工具
    print("=== 房价查询 ===")
    result = search_room_price(brand="全季", city="上海", prefer_high_floor=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 天气查询 ===")
    result = get_weather(city="上海")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n=== 周边POI ===")
    result = search_nearby_poi(hotel_address="上海南京西路", poi_types=["地铁", "景点"])
    print(json.dumps(result, ensure_ascii=False, indent=2))
