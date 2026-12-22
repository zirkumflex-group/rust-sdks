

#ifndef NVIDIA_VIDEO_ENCODER_FACTORY_H_
#define NVIDIA_VIDEO_ENCODER_FACTORY_H_

#include <memory>
#include <vector>

#include "api/environment/environment.h"
#include "api/video_codecs/sdp_video_format.h"
#include "api/video_codecs/video_encoder_factory.h"
#include "nvenc_device.h"

namespace webrtc {

class NvidiaVideoEncoderFactory : public VideoEncoderFactory {
 public:
  NvidiaVideoEncoderFactory();
  ~NvidiaVideoEncoderFactory() override = default;

  static bool IsSupported();

  std::unique_ptr<VideoEncoder> Create(const Environment& env,
                                       const SdpVideoFormat& format) override;

  // Returns a list of supported codecs in order of preference.
  std::vector<SdpVideoFormat> GetSupportedFormats() const override;

  std::vector<SdpVideoFormat> GetImplementations() const override;

  std::unique_ptr<EncoderSelectorInterface> GetEncoderSelector()
      const override {
    return nullptr;
  }

 private:
  static bool IsAv1Supported();

  std::vector<SdpVideoFormat> supported_formats_;
  // Made for the first encoder. Each encoder holds it too, so it is gone once the last of
  // both is.
  std::shared_ptr<NvencDevice> device_;
};

}  // namespace webrtc

#endif  // NVIDIA_VIDEO_ENCODER_FACTORY_H_
