#include <array>
#include <cassert>
#include <future>
#include "trans/simu/simu_stream.h"

int main()
{
    UC::Trans::SimuStream stream;
    assert(stream.Setup().Success());
    std::promise<void> release;
    auto ready = release.get_future().share();
    assert(stream.AppendCallback([ready](bool) { ready.wait(); }).Success());

    std::array<int, 2> source{17, 29};
    std::array<int, 2> destination{};
    int discarded = 0;
    void* hosts[]{&source[0], &source[1]};
    void* devices[]{&destination[0], &destination[1]};
    assert(stream.HostToDeviceAsync(hosts, devices, sizeof(int), 2).Success());
    // Reusing descriptors must not redirect copies already submitted.
    for (auto& host : hosts) { host = &discarded; }
    for (auto& device : devices) { device = &discarded; }
    release.set_value();
    assert(stream.Synchronized().Success());
    assert(destination == source);
    assert(discarded == 0);
}
