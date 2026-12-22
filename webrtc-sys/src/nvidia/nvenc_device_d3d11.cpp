#include "nvenc_device.h"

#include <windows.h>

#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <wrl/client.h>

#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "api/scoped_refptr.h"
#include "api/video/i420_buffer.h"
#include "rtc_base/logging.h"
#include "rtc_base/string_utils.h"
#include "third_party/libyuv/include/libyuv/convert_from.h"
#include "third_party/libyuv/include/libyuv/planar_functions.h"

using Microsoft::WRL::ComPtr;

namespace webrtc {
namespace {

constexpr UINT kNvidiaVendorId = 0x10DE;

// An NVENC session whose input frames are NV12 textures, filled through one staging texture.
class NvEncoderD3D11 : public NvEncoder {
 public:
  NvEncoderD3D11(ComPtr<ID3D11Device> device,
                 ComPtr<ID3D11DeviceContext> context,
                 uint32_t width,
                 uint32_t height,
                 NV_ENC_BUFFER_FORMAT format)
      : NvEncoder(NV_ENC_DEVICE_TYPE_DIRECTX,
                  device.Get(),
                  width,
                  height,
                  format,
                  /*nExtraOutputDelay=*/0,
                  /*bMotionEstimationOnly=*/false,
                  /*bOutputInVideoMemory=*/false),
        device_(std::move(device)),
        context_(std::move(context)) {}

  ~NvEncoderD3D11() override { ReleaseTextures(); }

  bool Upload(VideoFrameBuffer& buffer) {
    // A screen that doesn't change is sent again from the same buffer, and its picture is
    // still in the texture.
    void* const input = GetNextInputFrame()->inputPtr;
    if (uploaded_.get() == &buffer && uploaded_to_ == input) {
      return true;
    }
    uploaded_ = nullptr;
    // Keeps a converted frame alive until it is copied.
    webrtc::scoped_refptr<I420BufferInterface> i420;
    const NV12BufferInterface* nv12 = nullptr;
    if (buffer.type() == VideoFrameBuffer::Type::kNV12) {
      nv12 = buffer.GetNV12();
    } else if (!(i420 = buffer.ToI420())) {
      return false;
    }
    if (buffer.width() > GetMaxEncodeWidth() ||
        buffer.height() > GetMaxEncodeHeight()) {
      NVENC_THROW_ERROR("Frame larger than the NVENC input texture",
                        NV_ENC_ERR_INVALID_PARAM);
    }

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    HRESULT hr =
        context_->Map(staging_.Get(), 0, D3D11_MAP_WRITE, 0, &mapped);
    if (FAILED(hr)) {
      NVENC_THROW_ERROR("Mapping the NVENC staging texture failed",
                        NV_ENC_ERR_GENERIC);
    }
    uint8_t* y = static_cast<uint8_t*>(mapped.pData);
    const int pitch = static_cast<int>(mapped.RowPitch);
    // The chroma plane follows the texture's luma rows, whatever the frame's height.
    uint8_t* uv = y + static_cast<size_t>(pitch) * texture_height_;
    if (nv12) {
      libyuv::CopyPlane(nv12->DataY(), nv12->StrideY(), y, pitch,
                        nv12->width(), nv12->height());
      libyuv::CopyPlane(nv12->DataUV(), nv12->StrideUV(), uv, pitch,
                        nv12->ChromaWidth() * 2, nv12->ChromaHeight());
    } else {
      libyuv::I420ToNV12(i420->DataY(), i420->StrideY(), i420->DataU(),
                         i420->StrideU(), i420->DataV(), i420->StrideV(), y,
                         pitch, uv, pitch, i420->width(), i420->height());
    }
    context_->Unmap(staging_.Get(), 0);
    context_->CopyResource(static_cast<ID3D11Texture2D*>(input),
                           staging_.Get());
    uploaded_ = webrtc::scoped_refptr<VideoFrameBuffer>(&buffer);
    uploaded_to_ = input;
    return true;
  }

 private:
  void AllocateInputBuffers(int32_t count) override {
    if (GetPixelFormat() != NV_ENC_BUFFER_FORMAT_NV12) {
      NVENC_THROW_ERROR("NVENC on D3D11 takes NV12 input here",
                        NV_ENC_ERR_UNSUPPORTED_PARAM);
    }
    D3D11_TEXTURE2D_DESC desc = {};
    // An NV12 texture has even sides.
    desc.Width = (GetMaxEncodeWidth() + 1) & ~1u;
    desc.Height = (GetMaxEncodeHeight() + 1) & ~1u;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_NV12;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_RENDER_TARGET;
    texture_height_ = desc.Height;

    std::vector<void*> inputs;
    for (int32_t i = 0; i < count; i++) {
      ComPtr<ID3D11Texture2D> texture;
      if (FAILED(device_->CreateTexture2D(&desc, nullptr, &texture))) {
        NVENC_THROW_ERROR("Creating an NVENC input texture failed",
                          NV_ENC_ERR_OUT_OF_MEMORY);
      }
      inputs.push_back(texture.Get());
      textures_.push_back(std::move(texture));
    }
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = 0;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateTexture2D(&desc, nullptr, &staging_))) {
      NVENC_THROW_ERROR("Creating the NVENC staging texture failed",
                        NV_ENC_ERR_OUT_OF_MEMORY);
    }
    RegisterInputResources(inputs, NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX,
                           GetMaxEncodeWidth(), GetMaxEncodeHeight(),
                           /*pitch=*/0, GetPixelFormat());
  }

  void ReleaseInputBuffers() override { ReleaseTextures(); }

  void ReleaseTextures() {
    if (!m_hEncoder) {
      return;
    }
    UnregisterInputResources();
    textures_.clear();
    staging_.Reset();
    uploaded_ = nullptr;
  }

  ComPtr<ID3D11Device> device_;
  ComPtr<ID3D11DeviceContext> context_;
  std::vector<ComPtr<ID3D11Texture2D>> textures_;
  ComPtr<ID3D11Texture2D> staging_;
  uint32_t texture_height_ = 0;
  // The buffer whose picture an input texture holds, kept so that no new one takes its
  // address, and that texture.
  webrtc::scoped_refptr<VideoFrameBuffer> uploaded_;
  void* uploaded_to_ = nullptr;
};

class NvencD3D11Device : public NvencDevice {
 public:
  NvencD3D11Device(ComPtr<ID3D11Device> device,
                   ComPtr<ID3D11DeviceContext> context,
                   std::string name)
      : device_(std::move(device)),
        context_(std::move(context)),
        name_(std::move(name)) {}

  void* handle() const override { return device_.Get(); }
  NV_ENC_DEVICE_TYPE type() const override {
    return NV_ENC_DEVICE_TYPE_DIRECTX;
  }
  std::string name() const override { return name_; }

  std::unique_ptr<NvEncoder> CreateEncoder(
      uint32_t width,
      uint32_t height,
      NV_ENC_BUFFER_FORMAT format) override {
    return std::make_unique<NvEncoderD3D11>(device_, context_, width, height,
                                            format);
  }

  bool Upload(NvEncoder& encoder, VideoFrameBuffer& buffer) override {
    return static_cast<NvEncoderD3D11&>(encoder).Upload(buffer);
  }

 private:
  ComPtr<ID3D11Device> device_;
  ComPtr<ID3D11DeviceContext> context_;
  std::string name_;
};

// The first NVIDIA adapter, in the system's order; null on a machine without one.
ComPtr<IDXGIAdapter1> NvidiaAdapter(DXGI_ADAPTER_DESC1* desc) {
  ComPtr<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
    return nullptr;
  }
  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++) {
    if (SUCCEEDED(adapter->GetDesc1(desc)) &&
        desc->VendorId == kNvidiaVendorId &&
        !(desc->Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
      return adapter;
    }
    adapter.Reset();
  }
  return nullptr;
}

std::shared_ptr<NvencDevice> CreateDevice() {
  DXGI_ADAPTER_DESC1 desc = {};
  ComPtr<IDXGIAdapter1> adapter = NvidiaAdapter(&desc);
  if (!adapter) {
    return nullptr;
  }
  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> context;
  const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1,
                                      D3D_FEATURE_LEVEL_11_0};
  // One thread submits copies at 60 a second at most, so the driver's own worker threads
  // would only cost memory.
  const HRESULT hr = D3D11CreateDevice(
      adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
      D3D11_CREATE_DEVICE_VIDEO_SUPPORT |
          D3D11_CREATE_DEVICE_PREVENT_INTERNAL_THREADING_OPTIMIZATIONS,
      levels, ARRAYSIZE(levels), D3D11_SDK_VERSION, &device, nullptr,
      &context);
  if (FAILED(hr)) {
    RTC_LOG(LS_ERROR) << "Creating the D3D11 device for NVENC failed: 0x"
                      << webrtc::ToHex(static_cast<int>(hr));
    return nullptr;
  }
  // Each share encodes on a thread of its own, and NVENC uses the context too.
  ComPtr<ID3D11Multithread> multithread;
  if (SUCCEEDED(context.As(&multithread))) {
    multithread->SetMultithreadProtected(TRUE);
  }
  char name[256] = {};
  WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, name, sizeof(name) - 1,
                      nullptr, nullptr);
  return std::make_shared<NvencD3D11Device>(std::move(device),
                                            std::move(context), name);
}

}  // namespace

bool NvencDevice::IsAvailable() {
  DXGI_ADAPTER_DESC1 desc = {};
  return NvidiaAdapter(&desc) != nullptr;
}

std::shared_ptr<NvencDevice> NvencDevice::Acquire() {
  static std::mutex mutex;
  static std::weak_ptr<NvencDevice> shared;
  std::lock_guard<std::mutex> lock(mutex);
  std::shared_ptr<NvencDevice> device = shared.lock();
  // A driver update or a GPU reset leaves a dead device behind; the next session gets a new
  // one.
  if (device && FAILED(static_cast<ID3D11Device*>(device->handle())
                           ->GetDeviceRemovedReason())) {
    device = nullptr;
  }
  if (!device) {
    device = CreateDevice();
    shared = device;
  }
  return device;
}

}  // namespace webrtc
