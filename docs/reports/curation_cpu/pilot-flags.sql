WITH sample AS (
  SELECT flags, overall_score FROM quality_scores
  ORDER BY computed_at, episode_id LIMIT 5000
)
SELECT count(*) AS episodes, count(overall_score) AS scored,
       count(*) FILTER (WHERE len(flags) > 0) AS flagged,
       (SELECT list(struct_pack(flag := flag, episodes := n) ORDER BY n DESC, flag)
        FROM (SELECT flags AS flag, count(*) AS n
              FROM (SELECT unnest(flags) AS flags FROM sample) GROUP BY ALL)) AS breakdown
FROM sample
