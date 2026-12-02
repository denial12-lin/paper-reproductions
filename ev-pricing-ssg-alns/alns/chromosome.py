"""离散价格染色体的初始化、校验、编码和解码。"""

import numpy as np

from .types import PriceDomain


def validate_chromosome(
    chromosome: np.ndarray,
    domain: PriceDomain,
) -> np.ndarray:
    """严格校验并规范化一个可行价格染色体。

    逻辑：接受任意原始形状但要求元素总数正确且 dtype 为整数；展平后检查
    档位边界、每个 FCS 的全天偏移和以及相邻时段爬坡约束。
    输入：chromosome 为待校验数组，domain 为价格领域规则。
    输出：np.ndarray，独立的一维整数染色体副本。
    业务目的：为破坏、修复和求解状态提供统一的可行性入口。
    """
    values = np.asarray(chromosome)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError("chromosome 必须是整数染色体")
    if values.size != domain.size:
        raise ValueError(
            f"chromosome 长度必须为 {domain.size}，当前为 {values.size}"
        )

    normalized = values.astype(int, copy=True).reshape(-1)
    if np.any(normalized < domain.min_offset) or np.any(
        normalized > domain.max_offset
    ):
        raise ValueError(
            "chromosome 存在超出 "
            f"[{domain.min_offset}, {domain.max_offset}] 的价格档位"
        )

    matrix = normalized.reshape(domain.shape)
    if np.any(np.sum(matrix, axis=1) != 0):
        raise ValueError("chromosome 中每个 FCS 的全天价格偏移和必须为 0")
    if np.any(np.abs(np.diff(matrix, axis=1)) > domain.ramp_limit):
        raise ValueError(
            "chromosome 的相邻价格档位差不能超过 "
            f"{domain.ramp_limit}"
        )
    return normalized


def initialize_chromosome(
    initial_chromosome: np.ndarray | None,
    domain: PriceDomain,
) -> np.ndarray:
    """创建默认染色体或校验外部初始染色体。

    逻辑：未提供初始值时创建全零整数染色体；否则复用严格校验入口。
    输入：initial_chromosome 为整数数组或 None，domain 为价格领域规则。
    输出：np.ndarray，长度为 domain.size 的独立一维整数数组。
    业务目的：统一默认起点和外部起点的初始化语义。
    """
    if initial_chromosome is None:
        return np.zeros(domain.size, dtype=int)
    return validate_chromosome(initial_chromosome, domain)


def chromosome_to_matrix(
    chromosome: np.ndarray,
    domain: PriceDomain,
) -> np.ndarray:
    """将严格可行的一维染色体转换为领域矩阵。

    逻辑：先执行统一可行性校验，再按 FCS×时段形状重塑独立副本。
    输入：chromosome 为待转换整数数组，domain 为价格领域规则。
    输出：np.ndarray，形状为 domain.shape 的整数矩阵。
    业务目的：为邻域算子提供不重复约束逻辑的矩阵视图。
    """
    return validate_chromosome(chromosome, domain).reshape(domain.shape)


def encode_prices(
    prices: np.ndarray,
    domain: PriceDomain,
) -> np.ndarray:
    """将实际价格矩阵映射为最近离散档位的染色体。

    逻辑：检查价格矩阵形状和有限性，对每个价格选择距离最近的档位；
    等距时沿用 np.argmin 的首个索引规则，再转换为相对中心档位偏移。
    输入：prices 为 FCS×时段实际价格矩阵，domain 为价格领域规则。
    输出：np.ndarray，一维整数档位偏移；本函数不判断整体染色体可行性。
    业务目的：隔离价格离散映射与可行性校验，保持现有 MP 起点编码语义。
    """
    price_matrix = np.asarray(prices, dtype=float)
    if price_matrix.shape != domain.shape:
        raise ValueError(
            f"prices 形状必须为 {domain.shape}，当前为 {price_matrix.shape}"
        )
    if not np.all(np.isfinite(price_matrix)):
        raise ValueError("prices 必须全部为有限数值")

    distances = np.abs(
        price_matrix[..., None] - domain.price_segments.reshape(1, 1, -1)
    )
    offsets = np.argmin(distances, axis=2) - domain.center_index
    return offsets.astype(int).reshape(-1)


def decode_chromosome(
    chromosome: np.ndarray,
    domain: PriceDomain,
) -> tuple[np.ndarray, np.ndarray]:
    """宽容解码染色体为档位偏移矩阵和实际价格矩阵。

    逻辑：将输入转换为浮点数组并检查元素总数，随后按现有行为取整、
    裁剪到合法档位范围，再通过中心索引映射实际价格。
    输入：chromosome 为可转换为数值的数组，domain 为价格领域规则。
    输出：tuple[np.ndarray, np.ndarray]，分别为整数偏移矩阵和价格矩阵。
    业务目的：兼容优化器产生的连续或轻微越界候选，并统一价格解码。
    """
    offsets = np.rint(np.asarray(chromosome, dtype=float)).astype(int)
    if offsets.size != domain.size:
        raise ValueError(
            f"chromosome 长度必须为 {domain.size}，当前为 {offsets.size}"
        )

    offsets = np.clip(offsets, domain.min_offset, domain.max_offset)
    offset_matrix = offsets.reshape(domain.shape)
    prices = domain.price_segments[offset_matrix + domain.center_index]
    return offset_matrix, prices