#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>
namespace triplet_reserve {
inline std::size_t checked_capacity(std::size_t valid_blocks, std::size_t dimension,
                                    std::size_t max_triplets) {
  if (valid_blocks == 0 || dimension == 0) return 0;
  if (dimension > std::numeric_limits<std::size_t>::max() / dimension)
    throw std::length_error("triplet reserve dimension multiplication overflow");
  const std::size_t block_entries = dimension * dimension;
  if (valid_blocks > std::numeric_limits<std::size_t>::max() / block_entries)
    throw std::length_error("triplet reserve block count multiplication overflow");
  const std::size_t entries = valid_blocks * block_entries;
  if (entries > max_triplets)
    throw std::length_error("triplet reserve exceeds vector max_size");
  return entries;
}
}
