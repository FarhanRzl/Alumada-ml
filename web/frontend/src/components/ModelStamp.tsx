import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";

/** Stempel mode model: satu-satunya penanda kesiapan model di seluruh UI. */
export function ModelStamp() {
  const { data } = useQuery({
    queryKey: ["model"],
    queryFn: api.model,
    staleTime: 30_000,
  });

  if (!data) {
    return (
      <span className="stamp">
        <i className="dot" />
        menghubungi server…
      </span>
    );
  }

  return (
    <span className="stamp" data-ready={data.ready} title={data.verdict}>
      <i className="dot" />
      {data.ready ? (
        <>
          model <b>{data.name}</b>
        </>
      ) : (
        <>
          demo · <b>{data.name}</b> · model belum tersambung
        </>
      )}
    </span>
  );
}
