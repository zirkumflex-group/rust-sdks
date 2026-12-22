#include "nvenc_device.h"

#include <cuda.h>

#include "NvEncoder/NvEncoderCuda.h"
#include "cuda_context.h"
#include "i420_buffer_cuda.h"
#include "rtc_base/logging.h"

namespace webrtc {
namespace {

class NvencCudaDevice : public NvencDevice {
 public:
  // Takes over one reference to the shared context.
  explicit NvencCudaDevice(livekit_ffi::CudaContext* context)
      : context_(context) {}
  ~NvencCudaDevice() override { context_->Shutdown(); }

  void* handle() const override { return context_->GetContext(); }
  NV_ENC_DEVICE_TYPE type() const override { return NV_ENC_DEVICE_TYPE_CUDA; }
  std::string name() const override {
    char name[80] = {};
    CUdevice device;
    if (cuDeviceGet(&device, 0) == CUDA_SUCCESS) {
      cuDeviceGetName(name, sizeof(name), device);
    }
    return name;
  }

  std::unique_ptr<NvEncoder> CreateEncoder(
      uint32_t width,
      uint32_t height,
      NV_ENC_BUFFER_FORMAT format) override {
    const CUcontext context = context_->GetContext();
    if (cuCtxSetCurrent(context) != CUDA_SUCCESS) {
      NVENC_THROW_ERROR("Making the CUDA context current failed",
                        NV_ENC_ERR_INVALID_DEVICE);
    }
    return std::make_unique<NvEncoderCuda>(context, width, height, format, 0);
  }

  bool Upload(NvEncoder& encoder, VideoFrameBuffer& buffer) override {
    std::vector<uint8_t> scratch;
    return CopyFrameBufferToDeviceFrame(context_->GetContext(), buffer,
                                        *encoder.GetNextInputFrame(), scratch);
  }

 private:
  livekit_ffi::CudaContext* const context_;
};

}  // namespace

bool NvencDevice::IsAvailable() {
  return livekit_ffi::CudaContext::IsAvailable();
}

std::shared_ptr<NvencDevice> NvencDevice::Acquire() {
  // Counts its own references.
  auto* context = livekit_ffi::CudaContext::GetInstance();
  if (!context->Initialize()) {
    RTC_LOG(LS_ERROR) << "Failed to initialize CUDA context.";
    return nullptr;
  }
  return std::make_shared<NvencCudaDevice>(context);
}

}  // namespace webrtc
