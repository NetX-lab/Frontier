from dataclasses import dataclass, field
from typing import ClassVar, Mapping, Optional

from frontier.config.base_fixed_config import BaseFixedConfig
from frontier.config.precision_type import PrecisionType
from frontier.logger import init_logger
from frontier.types import DeviceSKUType

logger = init_logger(__name__)

OPERATIONS_PER_SECOND_PER_TFLOPS = 1e12


@dataclass
class BaseDeviceSKUConfig(BaseFixedConfig):
    fp16_tflops: float
    total_memory_gb: int
    gpu_platform: str = "cuda"
    #: vLLM's default_max_graph_size: the largest CUDA graph capture size vLLM
    #: builds by default on this device. vLLM uses 1024 on compute capability
    #: family 100 and 512 elsewhere; a SKU of that family overrides it.
    default_max_cudagraph_capture_size: ClassVar[int] = 512
    #: Vendor-published peak rate of dense arithmetic per operand precision,
    #: in TFLOPS (TOPS for integers): 1e12 operations per second. Figures the
    #: vendor states "with sparsity" are not peak rates of dense arithmetic
    #: and are not entered. A precision without an entry has no dense rate
    #: that was verified against the vendor's specification.
    peak_arithmetic_tflops: ClassVar[Mapping[PrecisionType, float]] = {}
    #: Vendor-published memory bandwidth in GB/s: 1e9 bytes per second.
    memory_bandwidth_gb_per_s: ClassVar[Optional[float]] = None

    def peak_arithmetic_rate(self, precision: PrecisionType) -> float:
        """Peak dense arithmetic operations per second at one operand precision."""
        if precision not in self.peak_arithmetic_tflops:
            raise ValueError(
                f"Device {self.get_type().name} has no peak arithmetic rate for precision "
                f"{precision.name}; {type(self).__name__}.peak_arithmetic_tflops covers "
                f"{sorted(known.name for known in self.peak_arithmetic_tflops)}."
            )
        return self.peak_arithmetic_tflops[precision] * OPERATIONS_PER_SECOND_PER_TFLOPS

    def memory_bandwidth(self) -> float:
        """Memory bandwidth in bytes per second."""
        if self.memory_bandwidth_gb_per_s is None:
            raise ValueError(
                f"Device {self.get_type().name} has no memory bandwidth; "
                f"{type(self).__name__}.memory_bandwidth_gb_per_s is not set."
            )
        return self.memory_bandwidth_gb_per_s * 1e9


@dataclass
class A40DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 150
    total_memory_gb: int = 45
    # NVIDIA A40 datasheet, columns without structural sparsity:
    # https://images.nvidia.com/content/Solutions/data-center/a40/nvidia-a40-datasheet.pdf
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 37.4,
        PrecisionType.FP16: 149.7,
        PrecisionType.BF16: 149.7,
        PrecisionType.INT8: 299.3,
        PrecisionType.INT4: 598.7,
    }
    memory_bandwidth_gb_per_s = 696.0

    @staticmethod
    def get_type():
        return DeviceSKUType.A40


@dataclass
class A100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 312
    total_memory_gb: int = 80
    # NVIDIA A100 datasheet, A100 80GB SXM column, figures without sparsity
    # (the 80GB PCIe card has the same rates and 1,935 GB/s):
    # https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 19.5,
        PrecisionType.FP16: 312.0,
        PrecisionType.BF16: 312.0,
        PrecisionType.INT8: 624.0,
    }
    memory_bandwidth_gb_per_s = 2039.0

    @staticmethod
    def get_type():
        return DeviceSKUType.A100

@dataclass
class A800DeviceSKUConfig(BaseDeviceSKUConfig):
    # A800的性能与A100相近，但有一些差异
    fp16_tflops: int = 320  # 可以根据实际情况调整
    total_memory_gb: int = 80
    # NVIDIA A800 datasheet (zh-CN, page footer "2494651，2022 年 10 月"; the
    # hosted copy's file name carries 2521686). Its specification table gives
    # the A800 80GB PCIe and A800 80GB SXM columns shared arithmetic rates and
    # separate bandwidths (1,935 and 2,039 GB/s); figures without sparsity.
    # FP32 from the Lenovo Press guide LP1813:
    # https://www.deepbaytech.com/images/nvidia-a800-datasheet-nvidia-a4-2521686-zhCN.pdf
    # https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-pcie-gpu
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 19.5,
        PrecisionType.FP16: 312.0,
        PrecisionType.BF16: 312.0,
        PrecisionType.INT8: 624.0,
    }
    memory_bandwidth_gb_per_s = 2039.0

    @staticmethod
    def get_type():
        return DeviceSKUType.A800
    
@dataclass
class H100DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 1000
    total_memory_gb: int = 80
    # NVIDIA H100 datasheet, H100 SXM column. Its Tensor Core rows are "shown
    # with sparsity. Specifications 1/2 lower without sparsity", so each entry
    # below FP32 is half the printed figure (1,979 and 3,958):
    # https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 67.0,
        PrecisionType.FP16: 989.5,
        PrecisionType.BF16: 989.5,
        PrecisionType.FP8: 1979.0,
        PrecisionType.INT8: 1979.0,
    }
    memory_bandwidth_gb_per_s = 3350.0

    @staticmethod
    def get_type():
        return DeviceSKUType.H100


@dataclass
class H800DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 989
    total_memory_gb: int = 80
    # No vendor data sheet of the H800 SXM module was verified in this task, so
    # no peak rate and no memory bandwidth is entered.

    @staticmethod
    def get_type():
        return DeviceSKUType.H800


@dataclass
class H200DeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: float = 989.5
    total_memory_gb: int = 141
    # NVIDIA H200 datasheet, H200 SXM column. Its Tensor Core rows are marked
    # "with sparsity" and print the H100 SXM figures (1,979 and 3,958), which
    # the H100 datasheet states are halved without sparsity:
    # https://dam-cdn.nvd.orangelogic.com/AssetLink/5o2qgy5d2835ve2pm11i62kv8mphqta8.pdf
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 67.0,
        PrecisionType.FP16: 989.5,
        PrecisionType.BF16: 989.5,
        PrecisionType.FP8: 1979.0,
        PrecisionType.INT8: 1979.0,
    }
    memory_bandwidth_gb_per_s = 4800.0

    @staticmethod
    def get_type():
        return DeviceSKUType.H200


@dataclass
class H20DeviceSKUConfig(BaseDeviceSKUConfig):
    # H20 values are grounded in local H20 worker inventory and the bundled
    # MegaScale-Infer hardware table used by this repository's evaluation notes.
    fp16_tflops: int = 148
    total_memory_gb: int = 96
    # No vendor data sheet of the H20 was verified in this task, so no peak
    # rate and no memory bandwidth is entered.

    @staticmethod
    def get_type():
        return DeviceSKUType.H20


@dataclass
class RtxPro6000DeviceSKUConfig(BaseDeviceSKUConfig):
    # NVIDIA RTX PRO 6000 Blackwell Server Edition: 96 GB GDDR7 and
    # 1 PFLOP FP16/BF16 Tensor Core throughput per NVIDIA's official specs.
    fp16_tflops: int = 1000
    total_memory_gb: int = 96
    # NVIDIA RTX PRO 6000 Blackwell Server Edition specifications. Whether the
    # Tensor Core rows (FP16/BF16 1 PFLOPS, FP8 2 PFLOPS, FP4 4 PFLOPS) include
    # sparsity was not verified in this task, so they are not entered:
    # https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 120.0,
    }
    memory_bandwidth_gb_per_s = 1597.0

    @staticmethod
    def get_type():
        return DeviceSKUType.RTX_PRO_6000


@dataclass
class MI355XDeviceSKUConfig(BaseDeviceSKUConfig):
    """AMD Instinct MI355X device metadata."""

    fp16_tflops: int = 2516
    total_memory_gb: int = 288
    gpu_platform: str = "rocm"
    # AMD Instinct MI355X GPU brochure, "AI Peak Theoretical Performance"
    # table, columns without sparsity: FP16 and BFLOAT16 2.5166 PFLOPS, FP8 and
    # INT8 5.0332; FP32 matrix 157.3 TFLOPS. The product page rounds them and
    # gives the 8 TB/s bandwidth:
    # https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-mi355x-gpu-brochure.pdf
    # https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html
    peak_arithmetic_tflops = {
        PrecisionType.FP32: 157.3,
        PrecisionType.FP16: 2516.6,
        PrecisionType.BF16: 2516.6,
        PrecisionType.FP8: 5033.2,
        PrecisionType.INT8: 5033.2,
    }
    memory_bandwidth_gb_per_s = 8000.0

    @staticmethod
    def get_type():
        return DeviceSKUType.MI355X
