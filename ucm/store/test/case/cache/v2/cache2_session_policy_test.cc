/**
 * MIT License
 *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 */
#include "cache/v2/session_policy.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <gtest/gtest.h>

namespace UC::Cache2 {
namespace {

SessionPolicy::Id MakeId(uint32_t value)
{
    SessionPolicy::Id id{};
    std::memcpy(id.data(), &value, sizeof(value));
    return id;
}

class SessionTable {
public:
    explicit SessionTable(uint32_t entries = 16)
        : memory_(SessionPolicy::Bytes(entries)), policy_(memory_.data(), entries, state_)
    {
        policy_.Initialize();
    }

    SessionPolicy& Get() { return policy_; }

private:
    SessionPolicy::State state_{};
    std::vector<std::byte> memory_;
    SessionPolicy policy_;
};

TEST(Cache2SessionPolicy, OneSessionCountsABlockOnce)
{
    SessionTable table;
    auto& policy = table.Get();
    const auto session = policy.Open();
    const auto block = MakeId(1);
    ASSERT_NE(session, 0u);
    ASSERT_TRUE(policy.Access(session, block, 10, 1800, 4));
    ASSERT_TRUE(policy.Access(session, block, 11, 1800, 4));
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Scope, 11, 1800, 2), 4u);
    EXPECT_EQ(policy.Depth(block), 4u);
}

TEST(Cache2SessionPolicy, DistinctSessionsShareUntilEachCompletes)
{
    SessionTable table;
    auto& policy = table.Get();
    const auto first = policy.Open();
    const auto second = policy.Open();
    const auto block = MakeId(2);
    ASSERT_TRUE(policy.Access(first, block, 1, 1800, 2));
    ASSERT_TRUE(policy.Access(second, block, 2, 1800, 2));
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Scope, 2, 1800, 2), 5u);

    policy.Complete(first);
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Scope, 2, 1800, 2), 4u);
    policy.Complete(second);
    policy.Complete(second);
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Ended, 2, 1800, 2), 1u);
    EXPECT_FALSE(policy.Live(second));
}

TEST(Cache2SessionPolicy, StaleEpochDoesNotCloseTheReplacementSession)
{
    SessionTable table;
    auto& policy = table.Get();
    const auto stale = policy.Open();
    policy.Complete(stale);
    const auto current = policy.Open();
    const auto block = MakeId(3);
    policy.Complete(stale);
    ASSERT_TRUE(policy.Live(current));
    ASSERT_FALSE(policy.Live(stale));
    ASSERT_TRUE(policy.Access(current, block, 5, 1800, 1));
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Session, 5, 1800, 2), 4u);
}

TEST(Cache2SessionPolicy, RepeatedCrossSessionArrivalsRaiseSharedHeat)
{
    SessionTable table;
    auto& policy = table.Get();
    const auto block = MakeId(4);
    uint64_t tokens[3] = {};
    for (uint64_t& token : tokens) {
        token = policy.Open();
        ASSERT_TRUE(policy.Access(token, block, 8, 1800, 6));
        policy.Complete(token);
    }
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Scope, 8, 1800, 2), 3u);
    EXPECT_GT(policy.CrossHeat(block, 8, 1800), 1.0);
}

TEST(Cache2SessionPolicy, NotedDepthStaysEndedPrivateWithoutASession)
{
    SessionTable table;
    auto& policy = table.Get();
    const auto block = MakeId(5);
    policy.NoteDepth(block, 9, 3);
    EXPECT_EQ(policy.Depth(block), 9u);
    EXPECT_EQ(policy.Tier(block, LeafPolicy::Scope, 3, 1800, 2), 1u);
}

}  // namespace
}  // namespace UC::Cache2
