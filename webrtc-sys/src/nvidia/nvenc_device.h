#ifndef WEBRTC_NVIDIA_NVENC_DEVICE_H_
#define WEBRTC_NVIDIA_NVENC_DEVICE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "NvEncoder/NvEncoder.h"
#include "api/video/video_frame_buffer.h"

namespace webrtc {

// The GPU device NVENC sessions encode on: D3D11 on Windows, CUDA elsewhere.
//
// NVENC encodes the same on either. On Windows a CUDA context costs a process several
// hundred megabytes that a D3D11 device doesn't, and the driver keeps part of it after the
// context is gone.
class NvencDevice {
 public:
  // Whether this machine may have such a device, without creating one.
  static bool IsAvailable();

  // The process-wide device: made for the first caller, gone with the last reference. Null
  // when it can't be made.
  static std::shared_ptr<NvencDevice> Acquire();

  virtual ~NvencDevice() = default;

  // What NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS takes.
  virtual void* handle() const = 0;
  virtual NV_ENC_DEVICE_TYPE type() const = 0;
  // The GPU's name, for logs.
  virtual std::string name() const = 0;

  // Opens an encoder session with input frames of `format`. Throws NVENCException.
  virtual std::unique_ptr<NvEncoder> CreateEncoder(
      uint32_t width,
      uint32_t height,
      NV_ENC_BUFFER_FORMAT format) = 0;

  // Uploads `buffer` to the next input frame of `encoder`, which CreateEncoder of this
  // device made; false when the buffer can't be read. An NV12 buffer goes to an NV12 input
  // frame as it is, with nothing converted on the CPU. Throws NVENCException.
  virtual bool Upload(NvEncoder& encoder, VideoFrameBuffer& buffer) = 0;
};

}  // namespace webrtc

#endif  // WEBRTC_NVIDIA_NVENC_DEVICE_H_
